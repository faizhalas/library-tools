# Coconut Libtool: Text Analysis and Visualization for Everyone

<a href="https://www.coconut-libtool.com"><img src="images/coconut-web.jpg" width="900" alt="Coconut Libtool" /></a>

<!-- badges: start -->
[![Website](https://img.shields.io/website?url=https%3A%2F%2Fwww.coconut-libtool.com)](https://www.coconut-libtool.com)
[![Open the app](https://img.shields.io/badge/app-open%20in%20browser-0d7480)](https://coconut-libtool.streamlit.app/)
[![License](https://img.shields.io/github/license/manika-lamba/library-tools?color=blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25371573.svg)](https://doi.org/10.5281/zenodo.25371573)
<!-- badges: end -->

Coconut Libtool is a free, open-source web application for analyzing and visualizing text. It runs in your browser and needs no code, so librarians, researchers, teachers and students can try text mining without programming skills.

Upload your own texts, such as survey answers, reviews, abstracts, or an export from Scopus, Web of Science, PubMed Central and other databases. Then run any of nine analyses, from topic modeling and sentiment analysis to keyword networks and burst detection.

**[Open the app](https://coconut-libtool.streamlit.app)** \| **[Website](https://www.coconut-libtool.com)** \| **[Tutorial](https://www.coconut-libtool.com/information/tutorial)** \| **[Example files](https://www.coconut-libtool.com/sample-files)**

------------------------------------------------------------------------

## Reference Paper

> **Santosa, F. A., Lamba, M., George, C., & Downie, J. S.** (2024). Coconut Libtool: Bridging textual analysis gaps for non-programmers. *Proceedings of the Association for Information Science and Technology*, 61(1), 639–644.

**[Read the paper](https://doi.org/10.1002/pra2.1072)** \| **[Preprint on arXiv (open access)](https://doi.org/10.48550/arXiv.2406.05949)**

> **Please cite Coconut Libtool.** If you use it in a publication, cite the paper above and the version of the software you used, so others can repeat your analysis. See [How to Cite](#how-to-cite).

------------------------------------------------------------------------

## Setup

### Use it online

There is nothing to install and no account to create. Open **[coconut-libtool.streamlit.app](https://coconut-libtool.streamlit.app)**, choose a tool and upload your file. Files can be up to 100 MB, and uploads are erased after 60 minutes, so download your results in time.

### Run it on your computer

Before you start, make sure you have:

1.  **Python 3.11**, from [python.org](https://www.python.org/downloads/)
2.  **Git**, from [git-scm.com](https://git-scm.com/downloads)
3.  **An internet connection**, to download the packages and language models

Download the code and install the packages:

``` bash
git clone https://github.com/manika-lamba/library-tools.git
cd library-tools
python3.11 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then start the app and open <http://localhost:8501>:

``` bash
streamlit run Home.py
```

The packages include PyTorch, so the first install is large.

------------------------------------------------------------------------

## Overview

Text is everywhere in library and research work: open-ended survey answers, user feedback, chat logs, abstracts, full-text articles and digitized books. Python and R offer strong tools for studying it, but not everyone has the time or training to use them.

Coconut Libtool closes that gap. It puts established text mining methods behind simple menus, so you can go from a file to a visualization on one screen, then download the results for a report, a paper, or another program such as VOSviewer or Bibliometrix.

### Why "Coconut"?

Every part of the coconut tree is useful, from its leaves and shells to its oil, wood and husks. Coconut Libtool aims for the same: one place where each tool has its own job and all of them work together. 🌴

------------------------------------------------------------------------

## Workflow

``` mermaid
flowchart LR
    A["<b>1. Import</b><br/>Your own texts or<br/>a database export"] --> B["<b>2. Check and clean</b><br/>File Checker,<br/>Keywords Stem,<br/>word filters"]
    B --> C["<b>3. Analyze and visualize</b><br/>Keyword tools<br/>and text tools"]
    C --> D["<b>4. Download</b><br/>Images, tables<br/>and data files"]
```

### 1. Import

| Source | File type | Examples |
|----|----|----|
| Your own texts | `.csv` `.xls` `.xlsx` | Survey answers, reviews, posts |
| Scopus | `.csv` | Titles, abstracts, keywords |
| Web of Science | `.txt` (tab delimited) | Titles, abstracts, keywords |
| PubMed Central | `.xml` `.tar.gz` | Full-text articles |
| HathiTrust | `.json` | Digitized books |
| Lens.org | `.csv` | Scholarly works, patents |
| Dimensions | `.csv` | Publications, MeSH terms |
| OpenAlex | `.csv` | Works and keywords |

WordCloud reads `.txt`, `.csv`, `.xls` and `.xlsx` files only.

**Using your own data?** Put one text per row in a column named `Abstract`. For the keyword tools, name the column `Keyword` and separate keywords with `;`. Add a `Year` column for Burst Detection.

No data yet? Try one of the [example files](https://www.coconut-libtool.com/sample-files).

### 2. Check and clean

- **File Checker**: shows which tools can read your file before you start
- **Keywords Stem**: reduces keywords to their base form, so "library" and "libraries" count as one keyword
- **Cleaning options in the text tools**: remove words you choose, punctuation and publishers' copyright statements

### 3. Analyze and visualize

Nine tools in two groups: **keyword tools** and **text tools**. They are described below.

### 4. Download

Depending on the tool, you can save visualizations as images or HTML, and results as CSV files.

------------------------------------------------------------------------

## Analytical Methods

### Keyword tools

- **Keywords Stem**: lemmatization or stemming of a keywords column, with a list of what changed. The cleaned file also works in VOSviewer and Bibliometrix
- **Bidirected Network**: two-way links between keywords, found with association rules, with adjustable support and confidence, a table of rules and an interactive network
- **Sunburst**: up to four columns of your choice as nested rings, such as document type, source and year, or region and answer in a survey. Slices can be sized by record count and coloured by a number such as citations
- **Burst Detection**: words that rose suddenly and when, found with Kleinberg's algorithm. Shows line graphs or a heatmap, for single words or phrases of two or three words

### Text tools

- **Topic Modeling**: groups texts into themes with three methods:
  - **LDA** (pyLDA), with an interactive topic map and a coherence score
  - **Biterm**, for short texts such as titles
  - **BERTopic**, with a choice of embedding models, one of them multilingual, and optional AI-generated topic labels
- **Scattertext**: an interactive plot of the words two groups of texts use, comparing sources, years, chosen words or your own labels
- **Sentiment Analysis**: scores each text as positive, negative or neutral with TextBlob or VADER (NLTK)
- **Shifterator**: word shift graphs that rank the words that make two sets of texts different, using proportion shifts, Shannon entropy, Tsallis entropy, Kullback-Leibler divergence or Jensen-Shannon divergence
- **WordCloud**: the most frequent words in a text, with control over size, colours and removed words

The text tools are built for English, including their stop word lists and lemmatization.

------------------------------------------------------------------------

## Screenshots

The screenshots use a Scopus sample file.

### Choose a tool

![Home page with the nine tools](images/readme/home.png)

### Check which tools can read your file

![File Checker](images/readme/file-checker.png)

### Keyword tools

<details>
<summary><b>Keywords Stem</b>: base form of each keyword</summary>

![Keywords Stem](images/readme/keywords-stem.png)
</details>

<details>
<summary><b>Bidirected Network</b>: two-way links between keywords</summary>

![Bidirected Network](images/readme/bidirected-network.png)
</details>

<details open>
<summary><b>Sunburst</b>: any columns as nested rings</summary>

![Sunburst](images/readme/sunburst.png)
</details>

<details>
<summary><b>Burst Detection</b>: words that rise fast</summary>

![Burst Detection](images/readme/burst-detection.png)
</details>

### Text tools

<details open>
<summary><b>Topic Modeling</b>: themes in your texts</summary>

![Topic Modeling](images/readme/topic-modeling.png)
</details>

<details>
<summary><b>Scattertext</b>: words two groups use</summary>

![Scattertext](images/readme/scattertext.png)
</details>

<details>
<summary><b>Sentiment Analysis</b>: tone of each text</summary>

![Sentiment Analysis](images/readme/sentiment-analysis.png)
</details>

<details>
<summary><b>Shifterator</b>: words that shift between two sets</summary>

![Shifterator](images/readme/shifterator.png)
</details>

<details>
<summary><b>WordCloud</b>: most frequent words</summary>

![WordCloud](images/readme/wordcloud.png)
</details>

------------------------------------------------------------------------

## How to Cite

**The software** (cite the version you used):

> Lamba, M., Santosa, F. A., Le, T., Wei, Y., & Tang, H. (2026, December 18). *Coconut Libtool* (Version 2.0.1) \[Computer software\]. Zenodo. <https://doi.org/10.5281/zenodo.25371573>

**The paper:**

> Santosa, F. A., Lamba, M., George, C., & Downie, J. S. (2024). Coconut Libtool: Bridging textual analysis gaps for non-programmers. *Proceedings of the Association for Information Science and Technology*, *61*(1), 639–644. <https://doi.org/10.1002/pra2.1072>

**Writing about the 2.0 features?** Also cite the 2025 poster:

> Lamba, M., Santosa, F. A., & Le, T. (2025). Coconut Libtool 2.0: Enhanced all-in-one data and text mining tool. *Proceedings of the Association for Information Science and Technology*, *62*(1), 1523–1525. <https://doi.org/10.1002/pra2.1455>

<details>
<summary><b>BibTeX</b></summary>

``` bibtex
@software{lamba_2026_coconut,
  author    = {Lamba, Manika and Santosa, Faizhal Arif and Le, Tam and Wei, Yujia and Tang, Hewei},
  title     = {Coconut Libtool},
  version   = {2.0.1},
  publisher = {Zenodo},
  year      = {2026},
  month     = dec,
  doi       = {10.5281/zenodo.25371573},
  url       = {https://doi.org/10.5281/zenodo.25371573}
}

@article{santosa_2024_coconut,
  author  = {Santosa, Faizhal Arif and Lamba, Manika and George, Crissandra and Downie, J. Stephen},
  title   = {Coconut Libtool: Bridging Textual Analysis Gaps for Non-Programmers},
  journal = {Proceedings of the Association for Information Science and Technology},
  volume  = {61},
  number  = {1},
  pages   = {639--644},
  year    = {2024},
  doi     = {10.1002/pra2.1072}
}
```
</details>

For MLA, Chicago, Harvard and IEEE styles, see [How to cite](https://www.coconut-libtool.com/start-analyzing#cite-h) on the website.

------------------------------------------------------------------------

## Authors

### Creators

- **[Manika Lamba](https://manika-lamba.github.io/)**, University of Oklahoma: project lead and co-creator (2022–present)
- **[Faizhal Arif Santosa](https://faizhalas.github.io/)**, University of Sheffield: developer and co-creator (2022–2026)

### Contributors

- **Tam Le**, University of Oklahoma (2024–2025)
- **Hewei Tang**, University of Illinois Urbana-Champaign (2024)
- **Yujia Wei**, University of Illinois Urbana-Champaign (2024)
- **J. Stephen Downie**, University of Illinois Urbana-Champaign (2024)
- **Crissandra George**, Case Western Reserve University (2023)

Thank you to everyone who has helped build Coconut Libtool.

### Maintainer

Manika Lamba (manika@ou.edu)

------------------------------------------------------------------------

## Questions and Collaboration

- Found a bug or have an idea? [Open an issue](https://github.com/manika-lamba/library-tools/issues).
- For questions and collaborations, [contact us](https://www.coconut-libtool.com/contact-us). We would love to hear from you.

------------------------------------------------------------------------

## License

MIT License. Copyright 2026 Coconut Team.

See [LICENSE](LICENSE) for details.
