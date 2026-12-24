"""Create reports/Baseline.pdf from a completed experiment, without retraining."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.graphics.shapes import Drawing, Rect, String, Line

NAMES = ['RandomForest', 'GAPSO_RF', 'Bagging', 'GradientBoosting']
LABELS = ['Random Forest', 'GA-PSO RF', 'Bagging', 'Gradient Boosting']
PALETTE = ['#426A9E', '#167D83', '#CB8A38', '#94598C']
INK = colors.HexColor('#203047')
TEAL = colors.HexColor('#167D83')


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('research_results/four_models_v1'))
    parser.add_argument('--output', type=Path, default=Path('reports'))
    args = parser.parse_args()
    run, out = args.run, args.output
    if not (run/'COMPLETED.json').exists():
        parser.error('Complete the experiment before building its report.')
    out.mkdir(parents=True, exist_ok=True)
    folds = read_csv(run/'fold_metrics.csv')
    predictions = read_csv(run/'outer_predictions.csv')
    manifest = json.loads((run/'manifest.json').read_text())
    audit = json.loads((run/'data_audit.json').read_text())
    external = read_csv(run/'external_metrics.csv') if (run/'external_metrics.csv').exists() else []
    groups = {n: [r for r in folds if r['model'] == n] for n in NAMES}
    avg = lambda n, k: mean(float(r[k]) for r in groups[n])
    sd = lambda n, k: stdev(float(r[k]) for r in groups[n]) if len(groups[n]) > 1 else 0
    comparison = []
    for n, label in zip(NAMES, LABELS):
        comparison.append({'Model': label, 'Accuracy at 0.5 (%)': round(avg(n,'default_accuracy')*100,1),
                           'Accuracy with tuned threshold (%)': round(avg(n,'accuracy')*100,1),
                           'Sensitivity with tuned threshold (%)': round(avg(n,'sensitivity')*100,1),
                           'Specificity with tuned threshold (%)': round(avg(n,'specificity')*100,1),
                           'ROC-AUC': round(avg(n,'roc_auc'),3)})
    with (out/'model_comparison.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=comparison[0]);writer.writeheader();writer.writerows(comparison)
    body=ParagraphStyle('Body',fontName='Helvetica',fontSize=9.5,leading=14,textColor=INK,spaceAfter=10)
    small=ParagraphStyle('Small',parent=body,fontSize=8,leading=11,spaceAfter=6)
    title=ParagraphStyle('Title',parent=body,fontName='Helvetica-Bold',fontSize=27,leading=32,spaceAfter=17)
    head=ParagraphStyle('Heading',parent=body,fontName='Helvetica-Bold',fontSize=17,leading=22,textColor=TEAL,spaceAfter=13)
    story=[]
    def p(text,style=body):return Paragraph(text,style)
    def para(text):story.append(p(text))
    def heading(text):story.append(p(text,head))
    def page():story.append(PageBreak())
    def table(rows,widths,size=8):
        cell=ParagraphStyle('Cell',parent=body,fontSize=size,leading=size+3,spaceAfter=0)
        t=Table([[p(escape(str(v)),cell) for v in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E7F1F2')),
                              ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,TEAL),
                              ('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#D6DEE5')),
                              ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                              ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
        story.append(t);story.append(Spacer(1,12))
    def bars(values,caption,height=235):
        d=Drawing(487,height);bottom=44;top=height-32
        d.add(String(40,height-12,caption,fontName='Helvetica-Bold',fontSize=10,fillColor=INK))
        for tick in [0,25,50,75,100]:
            yy=bottom+(top-bottom)*tick/100
            d.add(Line(40,yy,480,yy,strokeColor=colors.HexColor('#DEE5EA'),strokeWidth=.5))
            d.add(String(10,yy-3,str(tick),fontSize=8,fillColor=INK))
        for i,(v,label,col) in enumerate(zip(values,LABELS,PALETTE)):
            xx=63+i*108;hh=(top-bottom)*v/100
            d.add(Rect(xx,bottom,55,hh,fillColor=colors.HexColor(col),strokeColor=None))
            d.add(String(xx+27,bottom+hh+5,f'{v:.1f}%',fontSize=9,textAnchor='middle',fillColor=INK))
            d.add(String(xx+27,24,label.replace('Gradient Boosting','Gradient Boost'),fontSize=8,textAnchor='middle',fillColor=INK))
        story.append(d);story.append(Spacer(1,10))

    story.append(p('HEARTGAPSO ENSEMBLES',small))
    story.append(p('Heart Disease Prediction<br/>Baseline Report',title))
    para('A four-model comparison using Random Forest, GA-PSO Random Forest, bagged decision trees and Gradient Boosting.')
    heading('Results at a glance')
    best=max(NAMES,key=lambda n:avg(n,'accuracy'))
    para(f"{LABELS[NAMES.index(best)]} has the highest mean selected-threshold accuracy in this run: <b>{avg(best,'accuracy')*100:.1f}%</b>. The same fitted configurations achieve <b>{avg(best,'default_accuracy')*100:.1f}%</b> at threshold 0.5. These policies have different sensitivity and specificity.")
    table([['Model','Accuracy at 0.5','Accuracy, selected threshold','ROC-AUC']]+[
        [r['Model'],f"{r['Accuracy at 0.5 (%)']:.1f}%",f"{r['Accuracy with tuned threshold (%)']:.1f}%",f"{r['ROC-AUC']:.3f}"] for r in comparison], [127,99,160,101])
    bars([avg(n,'default_accuracy')*100 for n in NAMES],'Mean outer accuracy at the default 0.5 threshold')
    para('These are development-validation results. The earlier 88.5% single-holdout score used a different protocol and is not directly comparable. Fold variation and external transfer must be considered before claiming superiority.')
    page()

    heading('1. Dataset and evaluation')
    para('The Cleveland file contains 303 records and 13 predictors: 139 positive and 164 negative under the mapping target &gt; 0. The original seed-42 stratified 61-record holdout is excluded; 242 records form the development set.')
    cfg=manifest['configuration']
    table([['Setting','Value'],['Outer validation',f"{cfg['outer_folds']} folds x {cfg['repeats']} repeats"],
           ['Inner validation',f"{cfg['inner_folds']} folds"],['Outer model fits',str(len(folds))],
           ['Preprocessing','Training-fold median imputation and Min-Max scaling'],
           ['Standard-model search',f"{cfg['search_candidates']} configurations selected by inner ROC-AUC"],
           ['GA-PSO search',f"{cfg['ga_budget']} fast-evaluation budget plus fidelity and stability checks"],
           ['Threshold policy','Maximize inner OOF balanced accuracy subject to sensitivity >= 80%']], [150,337])
    para('Every outer validation record is excluded from preprocessing, tuning, statistical seeding, feature search and threshold selection. GA-PSO feature selection is rerun inside each outer training partition. The inner sensitivity target is experimental, not a guarantee on outer or external data.')
    para('Inner threshold probabilities reuse training-selected configurations, so the inner scores are optimistic; the separate outer predictions provide the reported evaluation. GA-PSO retains its original composite objective and extra search stages. Budgets and objectives are not equal across methods.')
    heading('Reference-paper reproducibility')
    para('El-Shafiey et al. (2022) report 87.8% Cleveland accuracy for 10-fold validation and 95.6% for 70/30 holdout validation averaged over five runs. Their Figure 2 reports 165 positive and 138 negative records, differing from the local file. A dataset-version difference or reporting error remains unverified. Local labels were retained.')
    para('The published seven selected features also differ from the earlier project subset. Exact dataset provenance, partitioning and tuning must match before claiming a faithful reproduction.')
    page()

    heading('2. Detection and threshold trade-offs')
    table([['Model','Accuracy, mean +/- SD','Sensitivity, mean +/- SD','Specificity, mean +/- SD']]+[
        [label,*[f'{avg(n,k)*100:.1f} +/- {sd(n,k)*100:.1f}%' for k in ['accuracy','sensitivity','specificity']]]
        for n,label in zip(NAMES,LABELS)], [125,122,120,120])
    para('The table uses selected thresholds. Standard deviations describe outer-fold variation; they are not confidence intervals. Repeated folds overlap and are not independent samples.')
    table([['Model','Sensitivity at 0.5','Sensitivity, selected','Accuracy change']]+[
        [label,f'{avg(n,"default_sensitivity")*100:.1f}%',f'{avg(n,"sensitivity")*100:.1f}%',
         f'{(avg(n,"accuracy")-avg(n,"default_accuracy"))*100:+.1f} percentage points'] for n,label in zip(NAMES,LABELS)], [125,112,125,125])
    bars([avg(n,'sensitivity')*100 for n in NAMES],'Mean outer sensitivity with training-selected thresholds')
    para('Lower thresholds can detect more positive cases while increasing false alarms. The prediction command now demonstrates the separate hybrid vote. Those examples may include training records and are a demonstration, not an accuracy test.')
    page()

    heading('3. Out-of-fold confusion matrices')
    para('First repeat only: each of the 242 development records is predicted once by each method. Rows show actual labels (0 = absent, 1 = present); columns show predicted labels.')
    d=Drawing(487,475)
    for i,(n,label,col) in enumerate(zip(NAMES,LABELS,PALETTE)):
        cm=[[0,0],[0,0]]
        for r in predictions:
            if r['model']==n and int(r['repeat'])==0:
                cm[int(r['target'])][int(float(r['probability'])>=float(r['threshold']))]+=1
        xx=28+(i%2)*245;yy=270-(i//2)*235
        d.add(String(xx+82,yy+150,label,fontName='Helvetica-Bold',fontSize=11,textAnchor='middle',fillColor=INK))
        for rr in range(2):
            for cc in range(2):
                x=xx+cc*82;y=yy+(1-rr)*60
                d.add(Rect(x,y,82,60,fillColor=colors.HexColor(col) if rr==cc else colors.HexColor('#E9EFF3'),strokeColor=colors.white))
                d.add(String(x+41,y+24,str(cm[rr][cc]),fontSize=19,textAnchor='middle',fillColor=colors.white if rr==cc else INK))
        for cc,t in enumerate(['Absent','Present']):d.add(String(xx+41+82*cc,yy-16,t,fontSize=8,textAnchor='middle',fillColor=INK))
        d.add(String(xx+82,yy-34,'Predicted label',fontSize=8,textAnchor='middle',fillColor=INK))
        d.add(String(xx-6,yy+85,'0',fontSize=9,textAnchor='end',fillColor=INK))
        d.add(String(xx-6,yy+25,'1',fontSize=9,textAnchor='end',fillColor=INK))
    story.append(d)
    story.append(Spacer(1,20))
    para('False negatives appear in the bottom-left cell; false positives appear in the top-right. Counts across repeats are not pooled as if they represented independent patients.')
    page()

    heading('4. Feature stability and research questions')
    freq=json.loads((run/'feature_selection_frequency.json').read_text())
    d=Drawing(487,245)
    for i,(feature,count) in enumerate(sorted(freq.items(),key=lambda v:v[1],reverse=True)):
        y=220-i*17
        d.add(String(76,y+2,feature,textAnchor='end',fontSize=9,fillColor=INK))
        d.add(Rect(88,y,300*count/(cfg['outer_folds']*cfg['repeats']),11,fillColor=TEAL,strokeColor=None))
        d.add(String(398,y+2,str(count),fontSize=9,fillColor=INK))
    story.append(d)
    para(f"Feature-selection counts across outer fits; mean selected features: {avg('GAPSO_RF','feature_count'):.1f}. These measure stability, not medical causality.")
    table([['Research question','Evidence supplied','Remaining limit'],
           ['Ensemble comparison','Four methods on identical outer splits','Budgets and search objectives differ'],
           ['Feature stability','Selection rerun per outer training partition','Does not isolate a pure feature-selection effect'],
           ['Detection trade-off','Selected versus 0.5 thresholds','Experimental target, not clinical assurance'],
           ['Cross-site transfer','Locked models on three other cohorts','Historical data and severe missingness'],
           ['Reproducibility','Hashes, settings, row IDs and predictions','Broad novelty and superiority unestablished']], [111,185,191])
    para('Published studies already consider bagging and boosting for heart disease. This project extends the supplied paper; adding these classifiers alone is not a novelty claim. RELATED_WORK.md provides a focused source check.')
    page()

    heading('5. Cross-cohort transfer')
    para('Each model is refitted using only the 242 Cleveland development records, then tested at its fixed threshold on Hungarian, Swiss and VA records. External labels do not tune the models. Exact feature-plus-label overlaps with Cleveland are excluded.')
    table([['Cohort','Records','Positive','Missing ca','Missing thal']]+[
        [a['cohort'],a['rows'],a['positive'],f"{a['missing_fraction']['ca']*100:.1f}%",f"{a['missing_fraction']['thal']*100:.1f}%"] for a in audit[1:]], [110,75,75,110,117])
    if external:
        table([['Model','Cohort','Accuracy','Sensitivity','Specificity','ROC-AUC']]+[
            [LABELS[NAMES.index(r['model'])],r['cohort'],*[f'{float(r[k])*100:.1f}%' for k in ['accuracy','sensitivity','specificity']],f"{float(r['roc_auc']):.3f}"] for r in external], [118,73,72,76,77,71],size=7.5)
        g={r['cohort']:r for r in external if r['model']=='GAPSO_RF'}
        para(f"<b>Transfer limitation:</b> GA-PSO sensitivity is {float(g['Hungarian']['sensitivity'])*100:.1f}% on Hungarian records and {float(g['VA']['sensitivity'])*100:.1f}% on VA records. This is a substantial failure to transfer and must be reported alongside accuracy.")
    else:para('External testing was not enabled for this run.')
    para('Missing external measurements use Cleveland training medians. The Swiss cohort has only eight negative records before exclusions, making specificity unstable. Question marks are missing values; zero-coded measurements are not harmonized. Exact matching does not prove patient-level independence where identifiers are unavailable.')
    page()

    heading('6. Conclusions and project files')
    para('The observed development comparison favors Gradient Boosting for mean accuracy, but does not establish statistical superiority, calibrated probabilities, broad novelty or clinical reliability. Cross-site performance remains a major limitation. Future work includes equal-compute controls, GA-only and PSO-only ablations, categorical encoding, missing-data harmonization and verified contemporary validation.')
    table([['File or folder','Purpose'],['reports/Baseline.pdf','Complete project report'],
           ['reports/model_comparison.csv','Four-model table, readable in Excel'],['reports/Baseline_Draft.md','Editable research manuscript draft'],
           ['test_model.py','Verify saved baseline results'],
           ['research_results/','Generated models, predictions and experiment records'],
           ['JSON files','Settings, features, thresholds, search histories and verification status; no manual editing needed'],
           ['ensemble.py','Separate voting analysis and component comparisons']], [185,302])
    heading('References')
    refs=[
        'El-Shafiey et al. (2022). A hybrid GA and PSO optimized approach for heart-disease prediction based on random forest. DOI: 10.1007/s11042-022-12425-x.',
        'Scikit-learn documentation: Nested versus non-nested cross-validation; Tuning the decision threshold for class prediction. scikit-learn.org/stable/.',
        'A proposed technique for predicting heart disease using machine learning algorithms and an explainable AI method (2024). DOI: 10.1038/s41598-024-74656-2.',
        'Mahajan et al. (2024). A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets. DOI: 10.1007/s12553-024-00835-w.',
        'Local cohort documentation: heart+disease/heart-disease.names. Exact source and dataset hashes are retained in the experiment manifest.'
    ]
    for text in refs:story.append(p(escape(text),small))
    def decorate(canvas,doc):
        w,h=A4;canvas.setStrokeColor(colors.HexColor('#D6DEE5'));canvas.line(48,44,w-48,44)
        canvas.setFont('Helvetica',8);canvas.setFillColor(INK)
        canvas.drawString(48,30,'HeartGAPSO Ensembles | Baseline Report')
        canvas.drawRightString(w-48,30,str(doc.page))
    doc=SimpleDocTemplate(str(out/'Baseline.pdf'),pagesize=A4,rightMargin=54,leftMargin=54,
                          topMargin=48,bottomMargin=59,title='Heart Disease Prediction - Baseline Report',
                          author='HeartGAPSO Ensembles',pageCompression=1)
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate)
    print('Created',out/'Baseline.pdf')


if __name__=='__main__':main()
