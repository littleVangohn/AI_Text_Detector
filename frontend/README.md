# TextFlag 前端预览

在 frontend 中运行 npm ci 和 npm run dev，打开 http://127.0.0.1:5176/ 。npm run build 输出静态目录 dist。

main.js 的 demo() 是模拟检测入口。AI 字段与 run_check.py 的 ai 对齐，查重字段与 similarity 对齐。接入模型时替换该入口，并将 report.js 中按序号演示的高亮替换为 ai.sentences 与 similarity.highlights 的实际范围。PDF 由浏览器生成，当前为图片页。扫描 PDF 不含文字时请先 OCR。

不上传原文，历史记录仅在内存中保存。
