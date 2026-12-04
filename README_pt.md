# 🔬 Estrutura de Projeto Científico — Template Reprodutível (NanoCell)

Este repositório fornece uma **base estruturada e reprodutível** para projetos científicos (mestrado, doutorado ou pesquisa independente).
Ele funciona como um **repositório “guarda-chuva”**, agrupando experimentos, metadados e análises em um layout consistente.

---

## 💡 Por que um único repositório guarda-chuva?

- Mantém **todo o histórico da pesquisa** (metadados, pipelines, notebooks, análises) em um único lugar.
- Permite **comparação entre experimentos** e reutilização consistente de ferramentas.
- Suporta práticas de **pesquisa reprodutível e FAIR** — dados leves e scripts são versionados; dados pesados ficam em repositórios institucionais.

> 📘 O nome do repositório deve ser **geral**, não específico de um experimento.
> Exemplos:
> - `hca-nanotoxicology`
> - `bioinfo-transcriptomics`
> - `cp-senescence-multi-cell`

Se usar múltiplas linhagens celulares, use underscore (ex: `Huh7_Caco2`). Evite espaços e caracteres especiais.

---

## 📂 Estrutura do repositório

Cada experimento deve ser armazenado em uma pasta nomeada como:

`YYYY_MM_DD_CellLine_Perturbation_Time`  
(ex: `2025_05_09_Huh7_NPPS_24h`)

```
<repo_root>/
├─ images/
│  └─ <experiment>/
│     ├─ images/         # imagens brutas de microscopia
│     └─ illum/          # correção de iluminação (opcional)
├─ workspace/
│  ├─ metadata/
│  │  ├─ templates/               # modelo genérico de barcode_platemap/platemap
│  │  └─ <experiment>/            # copiado de templates/, preenchido
│  ├─ load_data_csv/<experiment>/
│  ├─ pipelines/
│  │  ├─ templates/               # modelo genérico de .cppipe (assaydev/analysis)
│  │  └─ <experiment>/            # .cppipe adaptado deste experimento
│  ├─ hca_pipeline/                # pacote Python compartilhado, agnóstico ao ensaio (não é por experimento)
│  ├─ assaydev/<experiment>/outlines_qc/
│  ├─ segmentation/
│  │  └─ cellpose/
│  │     ├─ model/                # modelos de segmentação já treinados, prontos para uso
│  │     ├─ training/             # dados de treinamento / referência
│  │     └─ objects/<experiment>/ # saídas de segmentação deste experimento
│  ├─ analysis/
│  │  ├─ templates/               # modelo genérico de notebooks
│  │  └─ <experiment>/analysis/   # cópia dos notebooks deste experimento + resultados/figuras
│  ├─ profiles/<experiment>/
│  ├─ backend/<experiment>/
│  └─ models/<experiment>/        # modelos de ML treinados (PCA/UMAP/LDA/etc.)
└─ workspace_dl/
   └─ <experiment>/notebooks/
```

> As subpastas `templates/` são material permanente da biblioteca, não
> exemplos avulsos — copie a partir delas para uma nova pasta `<experiment>/`
> a cada novo experimento, e depois adapte. `hca_pipeline/` e
> `segmentation/cellpose/model|training/` guardam o que é usado como está
> (código compartilhado, modelos já treinados) e nunca são por experimento.

---

## 🧪 Ambiente computacional (padrão NanoCell)

Este template utiliza **Pixi** para gerenciar um ambiente computacional reprodutível para análises de HCI/HCA.

O ambiente padrão do laboratório, chamado `hca-analysis`, foi definido para cobrir:

- notebooks (marimo — os notebooks de análise em `workspace/analysis/`; o JupyterLab também está disponível para eventuais `.ipynb` legados)
- análise de dados tabulares (profiles)
- controle de qualidade (QC)
- workflows com pycytominer
- análise com copairs (mAP)
- machine learning clássico
- visualização e estatística

Os arquivos principais são:

```
pixi.toml   # receita do ambiente
pixi.lock   # versões exatas dos pacotes
.pixi/      # ambiente local (não versionado)
```

### CellProfiler no Windows

Prefira o instalador estável oficial do CellProfiler para Windows. Ele já traz
os componentes compilados e normalmente **não exige** a instalação de um
compilador C/C++.

Se a instalação for feita a partir do código-fonte, ou se o `pip` não encontrar
um pacote binário e tentar compilar uma dependência, abra o **Visual Studio
Installer**, selecione a carga de trabalho **Desenvolvimento para desktop com
C++** e confirme estes componentes individuais:

- **Ferramentas de Build do MSVC para x64/x86** (versão estável mais recente);
- **SDK do Windows 11, série 10.0.26100**. A revisão exibida pelo instalador
  pode ser `10.0.26100.8249` ou outra mais recente da mesma série.

Não é necessário instalar a IDE completa do Visual Studio. Reserve espaço em
disco antes de começar: dependendo dos componentes já presentes e das opções
selecionadas, o download e a instalação podem ocupar aproximadamente **10–20
GB**.

Depois que o CellProfiler estiver instalado e tiver sido aberto e testado com
sucesso, as ferramentas de compilação podem ser removidas pelo **Visual Studio
Installer** (`Modificar` para retirar a carga de trabalho ou `Mais >
Desinstalar`). O CellProfiler já compilado normalmente continuará funcionando.
Entretanto, será preciso reinstalar essas ferramentas para recompilar, reparar
ou atualizar uma instalação baseada em código-fonte — portanto, em máquinas
com espaço suficiente, mantê-las evita trabalho futuro. Não remova o
**Microsoft Visual C++ Redistributable**, que pode ser necessário em tempo de
execução.

Referências: [CellProfiler](https://github.com/CellProfiler/CellProfiler) e
[Microsoft C++ Build Tools](https://learn.microsoft.com/cpp/overview/acquire-msvc).

### Harmony no Windows

Confira a versão com `pixi --version`. Use o Pixi **0.85 ou mais recente**.
Para atualizar uma versão antiga, execute `pixi self-update`.

No Windows, a instalação compila o `harmonypy` 2.x a partir do código-fonte.
No Visual Studio Installer, instale **Desenvolvimento para desktop com C++**
e selecione estes dois componentes:

- **C++ Clang Compiler for Windows**
- **MSBuild support for LLVM (clang-cl) toolset**

Na raiz do projeto, execute no Prompt de Comando:

```bat
scripts\install_windows.bat
```

O instalador detecta Visual Studio/Build Tools 2022 ou 2026 e exibe
`Using Visual Studio … with ClangCL`. Com o lock do projeto, as duas últimas
linhas esperadas são `harmonypy 2.1.0` e `inmoose imported`.

> **No dia a dia, use `scripts\pixi_windows.bat` no lugar de `pixi` no
> Prompt de Comando.** No Git Bash, use `bash scripts/pixi_windows.sh`.
> Até `pixi run` pode sincronizar o ambiente e recompilar o Harmony.

```bash
# Git Bash
bash scripts/pixi_windows.sh run marimo edit workspace/analysis/$EXP/analysis/00_convert_to_parquet.py
```

```bat
rem Prompt de Comando
scripts\pixi_windows.bat run marimo edit workspace\analysis\%EXP%\analysis\00_convert_to_parquet.py
```

#### Problemas comuns

| Erro | Solução |
| --- | --- |
| `failed to fetch conda-pypi mapping` | Verifique a conexão e tente de novo. Mantenha o `conda-pypi-map` habilitado. |
| Conflito de `botocore` com `python-dateutil` | Se o Pixi for anterior à versão 0.85, execute `pixi self-update`. |
| `ClangCL is not installed` | Instale os dois componentes do Clang listados acima. |
| `installation is incomplete` ou `could not find any instance of Visual Studio` | No Visual Studio Installer, escolha **Continuar** ou **Mais → Reparar**. |
| `Does not match the generator used previously` | Apague a pasta de compilação antiga `C:\tmp\harmonypy-build` e rode o instalador novamente. |
| `download failed!` ao baixar o Armadillo | Tente novamente. Se a rede bloquear o SourceForge, use o procedimento abaixo. |

Com o arquivo `armadillo-14.2.2.tar.xz` disponível localmente, extraia-o em
`C:\deps` e rode o instalador no mesmo Prompt de Comando:

```bat
mkdir C:\deps
tar -xf armadillo-14.2.2.tar.xz -C C:\deps
set "CMAKE_ARGS=-DFETCHCONTENT_SOURCE_DIR_ARMADILLO=C:/deps/armadillo-14.2.2"
scripts\install_windows.bat
```

### Atualizar um projeto antigo

1. Crie um projeto novo com `pixi exec cruft create https://github.com/labnanocell/cookiecutter-lcp`.
2. Em `workspace/`, copie as pastas de cada experimento para os mesmos caminhos no projeto novo: `metadata/{EXP}/`, `backend/{EXP}/`, `images/{EXP}/`, `pipelines/{EXP}/`, `analysis/{EXP}/`, `profiles/{EXP}/` e `models/{EXP}/`. Mantenha os originais durante a migração.
3. Use o `hca_pipeline/`, as pastas `templates/`, os `scripts/` e os arquivos `pixi.*` do projeto novo.
4. Para os experimentos que ainda vão ser analisados, use os notebooks novos de `workspace/analysis/templates/` na pasta de análise do experimento e rode a partir do NB00 (`00_convert_to_parquet.py`).
5. Só apague o projeto antigo depois de conferir os arquivos copiados e os resultados no projeto novo.

### Como usar

Instalar o ambiente:

```bash
pixi install
pixi run install-browser  # instala o Chromium usado na exportação de PDFs
pixi run check
```

Editar um notebook (marimo, editor reativo no navegador):

```bash
pixi run marimo edit workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py
```

Executar um notebook sem interface, de forma determinística (ex.: CI ou rodar o pipeline completo):

```bash
pixi run python workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py
```

Abrir o JupyterLab (necessário apenas para eventuais `.ipynb` legados):

```bash
pixi run lab
```

Testar novamente o ambiente, quando necessário:

```bash
pixi run check
```

### Boas práticas

- **Nunca versionar a pasta `.pixi/`**
- **Sempre versionar `pixi.toml` e `pixi.lock`**
- **Não atualizar o ambiente principal diretamente**

> ⚠️ Atualizações devem ser testadas em branch separada antes de serem incorporadas.

---

## ⚙️ Sobre os prompts do Cookiecutter

Ao criar o projeto, você deverá preencher alguns campos:

- **Obrigatórios:** usados para nome de pastas/repositório
- **Opcionais:** ajudam na descrição do projeto
- **Default:** valor sugerido se pressionar Enter
- **Múltiplas linhagens:** usar underscore (`Huh7_Caco2`)

---

## 🚀 Passo 1 — Definir o experimento

Cada experimento deve ter um identificador único:

```
YYYY_MM_DD_CellLine_Perturbation_Time
```

Exemplo:

```bash
EXP=2025_06_28_Huh7_NPPS_24h
```

---

## 🚀 Passo 2 — Criar a estrutura

```bash
mkdir -p images/$EXP/images
mkdir -p images/$EXP/illum

mkdir -p workspace/metadata/$EXP/platemap
cp workspace/metadata/templates/* workspace/metadata/$EXP/

mkdir -p workspace/load_data_csv/$EXP

mkdir -p workspace/pipelines/$EXP
cp workspace/pipelines/templates/* workspace/pipelines/$EXP/

mkdir -p workspace/assaydev/$EXP/outlines_qc
mkdir -p workspace/segmentation/cellpose/objects/$EXP

mkdir -p workspace/analysis/$EXP/analysis
cp workspace/analysis/templates/* workspace/analysis/$EXP/analysis/

mkdir -p workspace/backend/$EXP
mkdir -p workspace/profiles/$EXP
mkdir -p workspace/models/$EXP

mkdir -p workspace_dl/$EXP/notebooks
```

`workspace/hca_pipeline/` e `workspace/segmentation/cellpose/{model,training}/`
não são criados por experimento — já existem uma vez na raiz do repositório
e são compartilhados/importados, não copiados.

---

## ✅ Boas práticas

- **Nomeação:** `YYYY_MM_DD_CellLine_Treatment_Condition`
- **Versionamento:** versionar scripts, metadados e ambiente
- **Dados pesados:** armazenar fora (REDU, etc.)
- **Reprodutibilidade:** manter pipelines, notebooks e ambiente versionados

---

## 🔗 Links úteis

- CellProfiler: https://cellprofiler.org
- pycytominer: https://github.com/cytomining/pycytominer
- Cell Painting Gallery: https://broadinstitute.github.io/cellpainting-gallery/data_structure.html
- REDU (Unicamp): https://redu.unicamp.br
