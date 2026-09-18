"""
Generates a beautifully styled, print-ready HTML project report from PROJECT_REPORT.md.
Styled in high-contrast Emerald Green and Vivid Teal for AegisVision.
"""

import re
from pathlib import Path


def convert_md_to_html():
    report_md_path = Path("PROJECT_REPORT.md")
    if not report_md_path.exists():
        print("Error: PROJECT_REPORT.md not found.")
        return

    content = report_md_path.read_text(encoding="utf-8")

    html_lines = []
    in_code = False
    in_table = False

    for line in content.split("\n"):
        if line.startswith("```"):
            in_code = not in_code
            tag = "<pre><code>" if in_code else "</code></pre>"
            html_lines.append(tag)
            continue
        if in_code:
            html_lines.append(line.replace("<", "&lt;").replace(">", "&gt;"))
            continue

        if line.startswith("# "):
            html_lines.append(f"<h1 class='title'>{line[2:]}</h1>")
        elif line.startswith("## "):
            html_lines.append(f"<h2 class='section-head'>{line[3:]}</h2>")
        elif line.startswith("### "):
            html_lines.append(f"<h3 class='sub-head'>{line[4:]}</h3>")
        elif line.startswith("#### "):
            html_lines.append(f"<h4>{line[5:]}</h4>")
        elif line.startswith("|") and line.endswith("|"):
            if "---" in line:
                continue
            cells = [c.strip() for c in line.split("|")[1:-1]]
            tag = "th" if not in_table else "td"
            row_html = "".join([f"<{tag}>{c}</{tag}>" for c in cells])
            if not in_table:
                html_lines.append("<div class='table-container'><table><thead>")
                html_lines.append(f"<tr>{row_html}</tr>")
                html_lines.append("</thead><tbody>")
                in_table = True
            else:
                html_lines.append(f"<tr>{row_html}</tr>")
        elif line.strip().startswith("- "):
            html_lines.append(f"<li>{line.strip()[2:]}</li>")
        elif line.strip() == "---":
            if in_table:
                html_lines.append("</tbody></table></div>")
                in_table = False
            html_lines.append("<hr/>")
        else:
            if in_table and not line.startswith("|"):
                html_lines.append("</tbody></table></div>")
                in_table = False
            if line.strip():
                formatted = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', line)
                formatted = re.sub(r'\*(.*?)\*', r'<em>\1</em>', formatted)
                formatted = re.sub(r'`(.*?)`', r'<code>\1</code>', formatted)
                html_lines.append(f"<p>{formatted}</p>")

    if in_table:
        html_lines.append("</tbody></table></div>")

    body_content = "\n".join(html_lines)

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>AegisVision - Academic Project Report</title>
    <style>
        @page {{ size: A4; margin: 18mm; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            color: #1e293b;
            line-height: 1.6;
            margin: 40px auto;
            max-width: 860px;
            padding: 0 24px;
        }}
        .title {{
            text-align: center;
            font-size: 2.2rem;
            color: #047857;
            margin-bottom: 18px;
            border-bottom: 3px solid #059669;
            padding-bottom: 12px;
            letter-spacing: 0.5px;
        }}
        .section-head {{
            color: #065f46;
            margin-top: 32px;
            border-bottom: 1.5px solid #cbd5e1;
            padding-bottom: 6px;
        }}
        .sub-head {{ color: #0891b2; margin-top: 22px; }}
        pre {{
            background: #f8fafc;
            padding: 14px;
            border-radius: 6px;
            border-left: 4px solid #10b981;
            overflow-x: auto;
            font-size: 0.88rem;
            line-height: 1.45;
        }}
        code {{ font-family: Consolas, "Courier New", monospace; color: #b91c1c; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.95rem;
        }}
        th, td {{
            border: 1px solid #cbd5e1;
            padding: 10px 14px;
            text-align: left;
        }}
        th {{ background-color: #ecfdf5; font-weight: bold; color: #065f46; }}
        tr:nth-child(even) {{ background-color: #f8fafc; }}
        li {{ margin-bottom: 6px; }}
        .print-btn {{
            position: fixed;
            top: 20px;
            right: 20px;
            background: linear-gradient(135deg, #059669 0%, #0891b2 100%);
            color: white;
            padding: 10px 22px;
            border: none;
            border-radius: 6px;
            text-decoration: none;
            cursor: pointer;
            box-shadow: 0 3px 10px rgba(5, 150, 105, 0.3);
            font-weight: bold;
            font-size: 0.95rem;
        }}
        @media print {{
            .print-btn {{ display: none; }}
            body {{ margin: 0; padding: 0; max-width: 100%; }}
            pre {{ white-space: pre-wrap; }}
        }}
    </style>
</head>
<body>
    <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
    {body_content}
</body>
</html>"""

    out_path = Path("PROJECT_REPORT.html")
    out_path.write_text(html_template, encoding="utf-8")
    print(f"Generated print-ready report at: {out_path.resolve()}")


if __name__ == "__main__":
    convert_md_to_html()
