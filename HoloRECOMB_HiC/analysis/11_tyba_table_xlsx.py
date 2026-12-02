"""Write Supplementary Table 5 (Tyba array statistics, 19 species) as xlsx."""
import pandas as pd, sys
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter
src='results/Supplementary_Table_5_Tyba_arrays.tsv'
out=sys.argv[1] if len(sys.argv)>1 else 'results/Supplementary_Table_5_Tyba_array_statistics.xlsx'
d=pd.read_csv(src,sep='\t')
cols=[('species','Species'),('annotation','Assembly (haplotype)'),('chromosomes','Chromosomes'),('assembly_Mb','Chromosome-scale assembly (Mb)'),
('arrays','Tyba arrays (n)'),('arrays_per_Mb','Arrays per Mb'),('mean_array_kb','Mean array length (kb)'),('median_array_kb','Median array length (kb)'),
('max_array_kb','Longest array (kb)'),('Tyba_Mb','Total Tyba (Mb)'),('pct_assembly','Tyba (% of assembly)'),('median_spacing_kb','Median spacing between consecutive arrays (kb)'),
('IQR_spacing_kb','Spacing IQR (kb)'),('windows_1Mb_with_Tyba_pct','1-Mb windows containing Tyba (%)'),('largest_Tyba_free_Mb','Longest Tyba-free interval (Mb)')]
wb=Workbook(); ws=wb.active; ws.title='Supplementary Table 5'
ws['A1']='Supplementary Table 5. Tyba array statistics for 19 Rhynchospora species.'; ws['A1'].font=Font(bold=True)
ws.append([])
ws.append([h for _,h in cols])
for c in ws[3]: c.font=Font(bold=True); c.alignment=Alignment(wrap_text=True,vertical='top')
for _,r in d.iterrows():
    row=[]
    for k,_ in cols:
        v=r[k]
        if pd.isna(v): v='n.a.'
        elif isinstance(v,float): v=round(v,1 if k not in('arrays_per_Mb',) else 2)
        row.append(v)
    ws.append(row)
    ws.cell(ws.max_row,1).font=Font(italic=True)
n=ws.max_row+2
notes=['Tyba arrays are from the TRASH annotation of Wlodzimierz et al. on the haplotype used as Hi-C reference in each species; Tyba monomer runs less than 10 kb apart on the same chromosome were merged into one array.',
'Spacing is the distance between the midpoints of consecutive arrays on the same chromosome. Window occupancy is the percentage of non-overlapping 1-Mb windows that contain the midpoint of at least one array. The longest Tyba-free interval includes chromosome ends.',
'R. barbata: the annotation was made on a different assembly of the same accession than the Hi-C reference, so assembly size, arrays per Mb, percentage of assembly and window occupancy are not given (n.a.), and the longest Tyba-free interval is the longest gap between arrays (chromosome ends excluded).',
'IQR, interquartile range.']
for i,t in enumerate(notes): ws.cell(n+i,1,t)
for j,(k,h) in enumerate(cols,1): ws.column_dimensions[get_column_letter(j)].width=max(12,min(40,len(h)*0.7)) if j>2 else (22 if j==1 else 38)
ws.row_dimensions[3].height=60
wb.save(out); print(out)
