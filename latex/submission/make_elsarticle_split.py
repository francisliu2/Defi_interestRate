"""One-off port of the approved manuscript (commit f3b79b9) to elsarticle (Econometrics and Statistics).

Reads latex/optimal_long_short_merged.tex as committed in f3b79b9 and writes
  latex/A3_ecosta_main.tex        (main text + Appendices A-C + Proofs)
  latex/A3_ecosta_supplement.tex  (old Appendices D-E as online supplement S1-S2)
The body text is copied verbatim; only the class, the front matter, the appendix macro,
the bibliography style and the end-matter declarations change. Run once; afterwards the two
.tex files are the sources.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = subprocess.run(["git", "-C", str(ROOT), "show", "f3b79b9:latex/optimal_long_short_merged.tex"],
                     capture_output=True, text=True, check=True).stdout.splitlines()

def find(s, start=0):
    for i in range(start, len(src)):
        if src[i].startswith(s):
            return i
    raise KeyError(s)

i_macros = find("% ==== OPTIONAL RESULT-SCRIPT PROVENANCE")
i_appmacro = find("% ==== APPENDICES")
i_custom = find("% ==== CUSTOM COMMANDS")
i_begin = find("\\begin{document}")
i_intro = find("\\section{Introduction}") - 1          # keep the % ==== rule line above
i_common = find("\\section{Common Jumps and Moment-Matched Calibration}") - 1
i_proofs = find("\\section{Proofs}") - 1
i_ack = find("\\paragraph{Acknowledgements.}")
i_bibstyle = find("\\bibliographystyle{abbrvnat}")

macros = src[i_macros:i_appmacro] + src[i_custom:i_begin]   # provenance switch, commands, theorems
body_main = src[i_intro:i_common] + src[i_proofs:i_ack]
body_supp = src[i_common:i_proofs]
# trailing rule line of the supplement slice belongs to the Proofs heading
while body_supp and body_supp[-1].strip() in ("", "% ============================================================"):
    body_supp.pop()

COMMON_PRE = r"""\usepackage[textwidth=160mm,textheight=230mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx,booktabs,rotating,multirow,tabularx,placeins}
\usepackage{xcolor}
\usepackage{enumerate}
\setlength{\emergencystretch}{2em}
% the approved text writes the full stop in \paragraph{...}; elsarticle would add a second one
\makeatletter\def\els@aparagraph[#1]#2{\elsparagraph[#1]{#2}}\def\els@bparagraph#1{\elsparagraph*{#1}}\makeatother
\usepackage{xr-hyper}
"""
PENDING = r"\textcolor{red}{\textbf{[PENDING: #1]}}"

main_pre = r"""%% Econometrics and Statistics (Elsevier), article type "Annals of Computational and Financial Econometrics".
%% Ported from commit f3b79b9 (coauthor-approved text) by latex/submission/make_elsarticle_split.py.
\documentclass[preprint,11pt,authoryear]{elsarticle}
""" + COMMON_PRE + r"""\externaldocument{A3_ecosta_supplement}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\newcommand{\pending}[1]{""" + PENDING + r"""}

"""
main_pre += "\n".join(macros) + r"""

% elsarticle's \appendix sets \thesection to "Appendix A"; keep the heading, number refs as "A"
\makeatletter
\newcommand{\appendices}{\appendix\gdef\thesection{\@Alph\c@section}\gdef\thetable{\arabic{table}}\gdef\thefigure{\arabic{figure}}%
  \let\A@seccnt\@seccntformat
  \renewcommand{\@seccntformat}[1]{\ifnum\pdfstrcmp{##1}{section}=0 \appendixname~\fi\A@seccnt{##1}}}
\makeatother

\journal{Econometrics and Statistics}

\begin{document}

\begin{frontmatter}

\title{Evaluating Leveraged DeFi Long-Short Positions under Jump Risk}

% Author order set 3 Dec 2026 (Liu): Liu; Ginavar (corresponding); Pele; Haerdle.
\author[lgt]{Francis Liu}
\author[ase,cardo]{Andrei-Theodor Ginavar\corref{cor1}}
\ead{ginavarandrei19@stud.ase.ro}
\author[ase]{Daniel Traian Pele}
\author[hdl]{Wolfgang Karl H\"ardle}
\cortext[cor1]{Corresponding author.}
\nonumnote{\pending{ORCIDs of all authors; e-mails of Liu, Pele and H\"ardle}}

\affiliation[lgt]{organization={LGT Bank (Schweiz) AG},
            city={Zurich},
            country={Switzerland}}
\affiliation[ase]{organization={Department of Statistics and Econometrics, Bucharest University of Economic Studies},
            city={Bucharest},
            country={Romania}}
\affiliation[cardo]{organization={Cardo AI [PENDING: legal name]},
            city={Milan},
            country={Italy}}
\affiliation[hdl]{organization={[PENDING: H\"ardle's affiliation, as he wants it printed]}}

"""
# abstract + keywords + JEL from the approved text
i_abs0, i_abs1 = find("\\begin{abstract}"), find("\\end{abstract}")
kw = src[find("\\begin{keywords}") + 1].strip()
jel = src[find("\\begin{classcode}") + 1].strip()
main_pre += "\n".join(src[i_abs0:i_abs1 + 1]) + "\n\n\\begin{keyword}\n" + kw.replace("; ", " \\sep ") + \
    "\n\\JEL " + jel.replace("; ", " \\sep ") + "\n\\end{keyword}\n\n\\end{frontmatter}\n\n"

DECL = r"""
\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships
that could have appeared to influence the work reported in this paper.
\pending{each author to confirm, in particular Liu (LGT Bank) and Ginavar (Cardo AI)}

\section*{Declaration of generative AI and AI-assisted technologies in the writing process}
During the preparation of this work the authors used Claude (Anthropic) in order to assist with code,
typesetting and language editing. After using this tool, the authors reviewed and edited the content
as needed and take full responsibility for the content of the publication.
\pending{authors to confirm the tools used and their scope}

\section*{CRediT authorship contribution statement}
\pending{draft, each author to confirm or correct}
\textbf{Francis Liu:} Conceptualization, Methodology, Formal analysis, Software, Writing -- original draft.
\textbf{Andrei-Theodor Ginavar:} Methodology, Software, Validation, Data curation, Investigation, Writing -- original draft, Writing -- review \& editing.
\textbf{Daniel Traian Pele:} Supervision, Validation, Writing -- review \& editing.
\textbf{Wolfgang Karl H\"ardle:} Supervision, Writing -- review \& editing.

\section*{Data and code availability}
Raw data: public Aave v3 subgraph. Code and derived panels: Zenodo release on acceptance.

\section*{Supplementary material}
Appendices~S1 (common jumps and moment-matched calibration) and S2 (interest-rate carry and regime
switching) are in the online supplement.
"""

main_post = [l for l in src[i_ack:i_bibstyle]] + [DECL, r"\bibliographystyle{elsarticle-harv}",
             r"\bibliography{finance,additions}", "", r"\end{document}", ""]

Path(ROOT / "latex/A3_ecosta_main.tex").write_text(main_pre + "\n".join(body_main) + "\n" + "\n".join(main_post))

supp_pre = r"""%% Online supplement (old Appendices D-E of commit f3b79b9), Econometrics and Statistics submission.
\documentclass[preprint,11pt,authoryear]{elsarticle}
""" + COMMON_PRE + r"""\externaldocument{A3_ecosta_main}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
""" + "\n".join(macros) + r"""
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theequation}{S.\arabic{equation}}
\renewcommand{\thetable}{S.\arabic{table}}
\renewcommand{\thefigure}{S.\arabic{figure}}
\makeatletter\let\A@seccnt\@seccntformat\renewcommand{\@seccntformat}[1]{\ifnum\pdfstrcmp{#1}{section}=0 Appendix~\fi\A@seccnt{#1}}\makeatother

\begin{document}
\begin{frontmatter}
\title{Online Supplement to ``Evaluating Leveraged DeFi Long-Short Positions under Jump Risk''}
\author{Francis Liu}
\author{Andrei-Theodor Ginavar}
\author{Daniel Traian Pele}
\author{Wolfgang Karl H\"ardle}
\end{frontmatter}

\noindent Equation, section, table and proposition numbers without the prefix ``S'' refer to the main paper.

"""
Path(ROOT / "latex/A3_ecosta_supplement.tex").write_text(
    supp_pre + "\n".join(body_supp) + "\n\n\\bibliographystyle{elsarticle-harv}\n\\bibliography{finance,additions}\n\n\\end{document}\n")
print("main body lines", len(body_main), "supplement lines", len(body_supp))
