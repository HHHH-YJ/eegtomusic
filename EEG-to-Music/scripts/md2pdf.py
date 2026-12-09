import sys, markdown
md_path, html_path = sys.argv[1], sys.argv[2]
with open(md_path, encoding='utf-8') as f:
    body = markdown.markdown(f.read(), extensions=['tables', 'fenced_code'])
html = ("<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "@page{margin:0;} body{font-family:'Microsoft YaHei',sans-serif;padding:24px;line-height:1.7;}"
        "table{border-collapse:collapse;width:100%;margin:12px 0;} th,td{border:1px solid #999;padding:6px 10px;} th{background:#f0f0f0;}"
        "</style></head><body>" + body + "</body></html>")
with open(html_path, 'w', encoding='utf-8') as f:
    f.write(html)
print('html written', html_path)
