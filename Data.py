import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation



nettoye = {}

for k in ('simple', 'definition', 'detaille', "detail_varie") :
    d = pd.read_csv(f"/Users/vincenzo/Projet_NLP_LLM/Dataset_exp1_prompt/{k}_QWEN25_7B.csv")
    n = len(d)
    d = d[~d["texte"].str.contains(r"[\u4e00-\u9fff]")]
    d["texte"] = d["texte"].str.replace(r"^\s*(?:World|Sports|Business|Sci/Tech)(?: News)?\s*:\s*", "", regex=True)
    nettoye[k] = d
    print(k,n, "->", len(d))



N = 50   # textes par classe et par set
CLASSES = ["World", "Sports", "Business", "Sci/Tech"]   # codes 1, 2, 3, 4

# 1. Tirage au sort et mélange
tout = pd.concat([p.groupby("classe").sample(n=N, random_state=0).assign(set=k)
                  for k, p in nettoye.items()])
tout = tout.sample(frac=1, random_state=0)
fin = len(tout) + 1

# 2. Feuille d'annotation
wb = Workbook()
ws = wb.active
ws.title = "Annotation"
ws.append(["id", "texte", "code", "classe", "set"])
for i, (t, c, s) in enumerate(zip(tout["texte"], tout["classe"], tout["set"]), 1):
    ws.append([i, t, None, c, s])
    ws.cell(i + 1, 2).alignment = Alignment(wrap_text=True, vertical="top")
ws.column_dimensions["B"].width = 110
ws.column_dimensions["D"].hidden = True   # la classe demandée à Qwen
ws.column_dimensions["E"].hidden = True   # le set
ws["G1"] = "1 = World, 2 = Sports, 3 = Business, 4 = Sci/Tech, 0 = ambigu"
ws.freeze_panes = "A2"
choix = DataValidation(type="list", formula1='"1,2,3,4,0"', allow_blank=True)
ws.add_data_validation(choix)
choix.add(f"C2:C{fin}")

# 3. Une matrice par set, avec des formules
m = wb.create_sheet("Matrices")
m.column_dimensions["A"].width = 24
A = "Annotation!"
for k in nettoye:
    m.append([k])
    m.cell(m.max_row, 1).font = Font(bold=True)
    m.append(["demandé \\ lu"] + CLASSES + ["Ambigu"])
    d = m.max_row + 1
    for c in CLASSES:
        m.append([c] + [f'=COUNTIFS({A}$E$2:$E${fin},"{k}",{A}$D$2:$D${fin},"{c}",{A}$C$2:$C${fin},{code})'
                        for code in (1, 2, 3, 4, 0)])
    m.append(["bonnes étiquettes",
              f'=IFERROR((B{d}+C{d+1}+D{d+2}+E{d+3})/SUM(B{d}:F{d+3}),"")'])
    m.cell(m.max_row, 2).number_format = "0.0%"
    m.append(["textes annotés", f"=SUM(B{d}:F{d+3})"])
    m.append([" "])

wb.save("annotation.xlsx")
print(len(tout), "textes")


