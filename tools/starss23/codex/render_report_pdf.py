"""Render consolidated report_sections.json using ReportLab and an embedded Japanese font."""
import argparse
from tools.common.report_pdf import render_sections_pdf


def render(sections_path,output):
    render_sections_pdf(sections_path,output,
        header_left='STARSS23 足音による平均人数推定 / 全実験統合レポート',header_right='2026-12-08',
        footer_note='MAE・RMSEは人数単位。参考条件と未参照評価を区別する。',
        title='STARSS23 足音による平均人数推定 - 全実験統合レポート',author='実験結果統合',
        image_max_height=lambda path:220 if path.name=='noise_spectra.png' else 410)


def main():
    p=argparse.ArgumentParser();p.add_argument('--sections',default='workspace/starss23_auto_codex/starss23_report/report_sections.json');p.add_argument('--out',default='workspace/starss23_auto_codex/reports/pdf/starss23_experiment_report.pdf')
    a=p.parse_args();render(a.sections,a.out)

if __name__=='__main__':main()
