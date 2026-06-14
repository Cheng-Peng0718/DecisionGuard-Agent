"""Embedded stylesheet for the HTML/PDF report.

Tokens (deliberate, not default): paper white on cool slate ink; a single deep
teal for verified structure; a warm amber strictly reserved for the unverified
interpretation zone so the honesty boundary is colour-coded; a serif lead as the
one editorial signature; monospace for the audit trail to signal traceability.
Layout uses block + table flow only (wkhtmltopdf renders no flex/grid/SVG).
"""

REPORT_CSS = """
:root{
  --ink:#1b2430; --muted:#5d6b7a; --line:#e4e8ec;
  --teal:#0f6e6e; --teal-soft:#e7f1f1;
  --amber:#b45309; --amber-soft:#fff7ec;
  --paper:#ffffff; --backdrop:#eef1f4;
}
*{box-sizing:border-box;}
body{margin:0;background:var(--backdrop);
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  color:var(--ink);line-height:1.55;-webkit-print-color-adjust:exact;print-color-adjust:exact;}
.report{max-width:760px;margin:28px auto;background:var(--paper);
  padding:44px 48px 40px;box-shadow:0 1px 4px rgba(20,30,45,.08);}

.report-head{border-bottom:2px solid var(--teal);padding-bottom:16px;}
.eyebrow{color:var(--teal);font-size:11px;font-weight:700;letter-spacing:.16em;
  text-transform:uppercase;margin-bottom:10px;}
.report-title{font-size:27px;line-height:1.2;font-weight:700;margin:0 0 12px;letter-spacing:-.01em;}
.meta{font-size:12px;color:var(--muted);}

.section-label{font-size:12px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  color:var(--teal);margin:30px 0 12px;padding-bottom:6px;border-bottom:1px solid var(--line);}
.section-label.warn{color:var(--amber);}
.badge{display:inline-block;font-size:9.5px;font-weight:700;letter-spacing:.06em;
  text-transform:uppercase;padding:2px 7px;border-radius:10px;margin-left:9px;vertical-align:middle;}
.badge.ok{background:var(--teal-soft);color:var(--teal);}
.badge.ai{background:var(--amber-soft);color:var(--amber);}

.exec .lead{font-family:Georgia,"Times New Roman",serif;font-size:19px;line-height:1.5;
  color:var(--ink);margin:0;padding:4px 0 4px 18px;border-left:3px solid var(--teal);}

.findings-list{margin:4px 0 0;padding-left:22px;}
.findings-list li{margin:0 0 9px;padding-left:4px;}
.findings-list li::marker{color:var(--teal);font-weight:700;}
.cite{color:var(--teal);font-size:10px;font-weight:700;margin-left:2px;}

.table-cap{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);
  margin:20px 0 6px;}
.grouptable{width:100%;border-collapse:collapse;font-size:13.5px;}
.grouptable th{font-size:10px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);
  text-align:left;font-weight:600;padding:0 8px 6px 0;border-bottom:1px solid var(--line);}
.grouptable td{padding:7px 8px 7px 0;border-bottom:1px solid var(--line);vertical-align:middle;}
.g-label{font-weight:600;white-space:nowrap;}
.g-barcell{width:55%;}
.g-bar{display:inline-block;height:10px;background:var(--teal);border-radius:3px;min-width:3px;
  vertical-align:middle;}
.g-val{text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-weight:700;white-space:nowrap;}

.interpretation{background:var(--amber-soft);border-left:3px solid var(--amber);
  padding:8px 20px 10px;margin-top:26px;}
.interpretation .section-label{margin-top:14px;border-bottom-color:#f0e2cf;}
.interp-list{margin:4px 0 6px;padding-left:20px;}
.interp-list li{margin:0 0 8px;}

.method-note{font-size:12.5px;color:var(--muted);font-style:italic;margin:2px 0 14px;}
.refs{margin:0;padding-left:22px;font-size:12px;}
.refs li{margin:0 0 10px;}
.ref-text{display:block;color:var(--ink);}
.ref-prov{display:block;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  font-size:10.5px;color:var(--muted);margin-top:2px;word-break:break-word;}

@page{size:Letter;margin:16mm;}
@media print{body{background:#fff;}.report{box-shadow:none;margin:0;max-width:none;padding:0;}}
"""
