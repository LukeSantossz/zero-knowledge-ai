"""
Demo de zkML com EZKL — provar uma classificação privada sem revelar a entrada.

Este script treina uma rede neural pequena no dataset Iris, exporta para ONNX e
então executa o pipeline completo de conhecimento-zero do EZKL. O resultado
final é uma prova criptográfica de que:

    "Eu (o provador) conheço uma entrada privada X tal que o modelo comprometido
     a classifica como a classe C"

...enquanto o verificador só vê a classe prevista C e a prova — nunca a própria
entrada X. Essa é a essência do zkML: inferência verificável/terceirizada em que
os dados (ou o modelo, ou ambos) permanecem confidenciais.

Dependências: torch, onnx, ezkl, numpy. (Sem sklearn / hummingbird / sk2torch.)

Nota sobre a API do EZKL: o ezkl 23.0.5 (fixado aqui) expõe uma API *híbrida*. A
maioria das funções roda de forma síncrona, mas as que podem acessar a rede —
por exemplo get_srs — retornam um Future do asyncio que precisa ser aguardado
dentro de um event loop em execução. Para tratar os dois casos de forma
uniforme, rodamos o pipeline dentro do asyncio e aguardamos (await) qualquer
retorno que seja "awaitable" (veja `_call` abaixo).
"""

import asyncio
import inspect
import json
import os
import ssl
import sys
import urllib.request

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Layout de arquivos — cada etapa do EZKL consome/produz arquivos concretos em
# disco. Todos os arquivos gerados ficam em artifacts/ para manter a raiz do
# projeto limpa; concentrar os caminhos aqui torna explícito o fluxo de dados
# entre as etapas.
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(HERE, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(ARTIFACTS_DIR, "network.onnx")      # rede neural exportada
INPUT_PATH = os.path.join(ARTIFACTS_DIR, "input.json")        # a amostra de entrada (privada)
SETTINGS_PATH = os.path.join(ARTIFACTS_DIR, "settings.json")  # configuração do circuito
CALIBRATION_PATH = os.path.join(ARTIFACTS_DIR, "calibration.json")  # dados de calibração
COMPILED_PATH = os.path.join(ARTIFACTS_DIR, "model.compiled")  # modelo compilado em circuito
SRS_PATH = os.path.join(ARTIFACTS_DIR, "kzg.srs")             # structured reference string
VK_PATH = os.path.join(ARTIFACTS_DIR, "vk.key")               # chave de verificação (pública)
PK_PATH = os.path.join(ARTIFACTS_DIR, "pk.key")               # chave de prova (privada ao provador)
WITNESS_PATH = os.path.join(ARTIFACTS_DIR, "witness.json")    # witness = entrada + saídas
PROOF_PATH = os.path.join(ARTIFACTS_DIR, "proof.json")        # a prova de conhecimento-zero

IRIS_PATH = os.path.join(ARTIFACTS_DIR, "iris.data")          # cache do download do dataset

# Reprodutibilidade: uma seed fixa torna os pesos treinados — e, portanto, o
# circuito comprometido — determinísticos entre execuções.
torch.manual_seed(0)
np.random.seed(0)


def step(n, msg):
    """Imprime de forma legível a confirmação de que uma etapa do pipeline EZKL
    foi concluída."""
    print(f"[OK] Step {n}: {msg}")


# ===========================================================================
# 0. DADOS — baixa o dataset Iris real (sem sklearn).
# ===========================================================================
def load_iris():
    """Baixa o Iris do UCI (com fallback para um espelho no GitHub) e retorna os
    tensores de features/rótulos. O dataset serve apenas para *treinar* o modelo;
    no cenário ZK, uma única dessas linhas vira depois a entrada secreta."""
    sources = [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data",
        "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv",
    ]
    if not os.path.exists(IRIS_PATH):
        ctx = ssl.create_default_context()
        last_err = None
        for url in sources:
            try:
                with urllib.request.urlopen(url, context=ctx, timeout=30) as resp:
                    raw = resp.read().decode("utf-8")
                with open(IRIS_PATH, "w", encoding="utf-8") as fh:
                    fh.write(raw)
                last_err = None
                break
            except Exception as exc:  # problemas de rede/SSL — expor, não engolir
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"Could not download Iris dataset: {last_err}")

    classes = {"setosa": 0, "versicolor": 1, "virginica": 2,
               "Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
    features, labels = [], []
    with open(IRIS_PATH, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            # Ignora um possível cabeçalho CSV (formato do espelho).
            if parts[-1] not in classes:
                continue
            features.append([float(x) for x in parts[:4]])
            labels.append(classes[parts[-1]])

    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    return x, y


# ===========================================================================
# MODELO — um MLP simples de 2 camadas. É a computação que vamos provar depois.
# ===========================================================================
class IrisNet(nn.Module):
    """Classificador totalmente conectado de 2 camadas: 4 features -> 16 ocultos
    -> 3 classes."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


def train_model(x, y, epochs=200):
    """Treino supervisionado padrão. Os pesos treinados se tornam *parâmetros
    públicos e fixos* do circuito ZK — o verificador confia no modelo, e o
    provador prova um resultado dele sobre dados ocultos."""
    model = IrisNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        acc = (model(x).argmax(1) == y).float().mean().item()
    print(f"     trained model accuracy on full dataset: {acc:.3f}")
    return model


def export_onnx(model, sample):
    """Exporta para ONNX. O EZKL consome o grafo ONNX e o transforma em um
    circuito aritmético, então o modelo precisa estar nessa representação
    portátil e independente de framework antes de qualquer etapa ZK rodar."""
    # dynamo=False seleciona o exportador legado baseado em TorchScript: não
    # exige a dependência extra onnxscript e emite as operações simples
    # Gemm/Relu que o EZKL trata melhor.
    # Sem dynamic_axes: um circuito ZK é um sistema fixo de restrições, então o
    # shape de entrada precisa ser estático (batch de tamanho 1) — dimensões
    # simbólicas fazem o parser tract do EZKL falhar com "Undetermined symbol".
    torch.onnx.export(
        model,
        sample,
        MODEL_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamo=False,
    )


def write_input_json(sample):
    """Serializa a entrada no formato do EZKL: uma lista plana de floats sob a
    chave "input_data". Conceitualmente, esse é o *dado secreto do witness* —
    como marcamos a entrada como privada abaixo, seus valores são comprometidos,
    mas nunca divulgados na prova."""
    data = sample.detach().numpy().reshape(-1).tolist()
    with open(INPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"input_data": [data]}, fh)


# ===========================================================================
# PIPELINE EZKL
# ===========================================================================
async def _call(fn, *args, **kwargs):
    """Invoca uma função do EZKL e a aguarda (await) de forma transparente caso
    ela tenha retornado um Future. Algumas chamadas do EZKL (ex.: get_srs) são
    assíncronas por baixo dos panos e precisam ser aguardadas dentro de um event
    loop em execução; outras retornam valores comuns. Isso mantém o pipeline
    abaixo legível, independentemente de qual tipo seja cada chamada."""
    result = fn(*args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


async def run_ezkl_pipeline():
    import ezkl

    # --- Etapa 1: gen_settings ------------------------------------------------
    # As settings descrevem COMO o modelo vira um circuito: escala de ponto fixo,
    # número de linhas (logrows) e — crucialmente — a *visibilidade* de entradas,
    # saídas e parâmetros. Tornamos a ENTRADA PRIVADA (oculta do verificador) e a
    # SAÍDA PÚBLICA (a classe com que todos concordam). Os parâmetros do modelo
    # são "fixed" — embutidos no circuito como constantes públicas.
    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "private"
    run_args.output_visibility = "public"
    run_args.param_visibility = "fixed"
    await _call(ezkl.gen_settings, MODEL_PATH, SETTINGS_PATH, py_run_args=run_args)
    step(1, "gen_settings — circuit config created (input=private, output=public)")

    # --- Etapa 2: calibrate_settings ------------------------------------------
    # ML em ponto flutuante precisa ser quantizado para inteiros/elementos de
    # corpo para o ZK. A calibração roda o modelo sobre dados de amostra para
    # escolher fatores de escala que mantêm o circuito quantizado preciso e, ao
    # mesmo tempo, o menor/mais barato possível.
    await _call(
        ezkl.calibrate_settings,
        INPUT_PATH, MODEL_PATH, SETTINGS_PATH, target="resources",
    )
    step(2, "calibrate_settings — quantization scales optimized")

    # --- Etapa 3: compile_circuit ---------------------------------------------
    # Rebaixa o grafo ONNX + settings para o formato de circuito interno do EZKL.
    # Depois disso, o modelo deixa de ser "software" — é um sistema de restrições
    # polinomiais que o provador precisa satisfazer.
    await _call(ezkl.compile_circuit, MODEL_PATH, COMPILED_PATH, SETTINGS_PATH)
    step(3, "compile_circuit — model lowered to a ZK arithmetic circuit")

    # --- Etapa 4: get_srs -----------------------------------------------------
    # A Structured Reference String são os parâmetros públicos do esquema de
    # compromisso polinomial KZG (o resultado de uma cerimônia de trusted setup).
    # Tanto a chave de prova quanto a de verificação são derivadas dela.
    await _call(ezkl.get_srs, SETTINGS_PATH, srs_path=SRS_PATH)
    step(4, "get_srs — structured reference string obtained")

    # --- Etapa 5: setup -------------------------------------------------------
    # Deriva a chave de prova (usada pelo provador, grande) e a chave de
    # verificação (usada pelo verificador, pequena) para ESTE circuito específico.
    # A vk é o que um verificador publica/distribui; ela fixa exatamente contra
    # qual modelo se está provando.
    await _call(ezkl.setup, COMPILED_PATH, VK_PATH, PK_PATH, srs_path=SRS_PATH)
    step(5, "setup — proving key (pk) and verification key (vk) generated")

    # --- Etapa 6: gen_witness -------------------------------------------------
    # O witness é a atribuição completa de cada fio do circuito para a nossa
    # entrada concreta: os valores de entrada (privados) mais todos os valores
    # intermediários e de saída. É o segredo em torno do qual a prova é montada.
    await _call(ezkl.gen_witness, INPUT_PATH, COMPILED_PATH, WITNESS_PATH)
    step(6, "gen_witness — witness (private input + computed outputs) generated")

    # --- Etapa 7: prove -------------------------------------------------------
    # Produz a prova de conhecimento-zero: um objeto criptográfico curto que
    # atesta que existe um witness válido para a saída pública, SEM revelar os
    # fios da entrada privada.
    await _call(ezkl.prove, WITNESS_PATH, COMPILED_PATH, PK_PATH, PROOF_PATH,
                srs_path=SRS_PATH)
    step(7, "prove — zero-knowledge proof generated")

    # --- Etapa 8: verify ------------------------------------------------------
    # O verificador checa a prova usando APENAS as settings públicas, a chave de
    # verificação e a saída pública. Sucesso => o provador realmente rodou este
    # modelo sobre *alguma* entrada que resulta nesta classe, e a matemática
    # fecha — tudo isso sem o verificador jamais ver a entrada.
    ok = await _call(ezkl.verify, PROOF_PATH, SETTINGS_PATH, VK_PATH,
                     srs_path=SRS_PATH)
    step(8, "verify — proof checked by the verifier")
    return ok


def main():
    # Garante que os em-dashes / unicode das nossas mensagens sejam renderizados
    # em qualquer console (terminais Windows usam por padrão uma code page que
    # não é UTF-8).
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    print("=== zkML with EZKL: proving a private Iris classification ===\n")

    # Dados + treino (ML comum, acontece "em claro" no lado do provador).
    x, y = load_iris()
    model = train_model(x, y)

    # Escolhe UMA amostra para ser a entrada PRIVADA sobre a qual vamos provar.
    private_input = x[0:1]
    with torch.no_grad():
        logits = model(private_input)
        predicted_class = int(logits.argmax(1).item())

    print("\n--- Model output on the PRIVATE input (known only to the prover) ---")
    print(f"     raw logits     : {logits.numpy().reshape(-1)}")
    print(f"     predicted class: {predicted_class}")
    print("     (the verifier will confirm this class without seeing the input)\n")

    # Prepara os artefatos de que o EZKL precisa.
    export_onnx(model, private_input)
    write_input_json(private_input)

    # Roda o fluxo de 8 etapas do EZKL (dentro de um event loop — algumas
    # chamadas do EZKL são assíncronas).
    result = asyncio.run(run_ezkl_pipeline())

    print("\n=== RESULT ===")
    print(f"Verification result: {result}")


if __name__ == "__main__":
    main()
