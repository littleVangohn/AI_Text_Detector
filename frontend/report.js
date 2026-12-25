import {PDFDocument} from 'pdf-lib'

export async function save({name,text,ai,similarity}){
 const pdf=await PDFDocument.create()
 const canvas=document.createElement('canvas')
 canvas.width=1190;canvas.height=1684
 const ctx=canvas.getContext('2d')
 ctx.scale(2,2)
 const ink='#202b3d', muted='#576575', red='#dc4032',green='#137859'
 const rect=(x,y,w,h,color)=>{ctx.fillStyle=color;ctx.fillRect(x,y,w,h)}
 const font=(size,bold)=>ctx.font=(bold?'bold ':'')+size+'px Arial,"Microsoft YaHei",sans-serif'
 function write(value,x,y,size=11,color=ink,bold=false,width=505){
 font(size,bold);ctx.fillStyle=color;ctx.fillText(value,x,y,width)
 }
 function start(){
 rect(0,0,595,842,'white')
 write('TextFlag',44,47,19,red,true)
 write('双项检测 · 模拟报告',431,46,11,muted)
 rect(44,62,507,1,'#dbe1e5')
 }
 async function finish(){
 rect(44,787,507,1,'#dbe1e5')
 write('仅供页面预览 · 分数与标注均为模拟数据',44,810,10,muted)
 write(String(pdf.getPageCount()+1),526,810,10,muted)
 const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'))
 const img=await pdf.embedPng(await blob.arrayBuffer())
 pdf.addPage([595,842]).drawImage(img,{x:0,y:0,width:595,height:842})
 }
 start()
 write('文本检测报告',44,112,23,ink,true)
 write(name,44,144,13)
 write(new Date().toLocaleString('zh-CN'),44,167,10,muted)
 let y=196
 function metric(label,rate,detail,color){
 rect(44,y,507,117,'#f5f7f8')
 write(label,62,y+31,13,ink,true)
 write((rate*100).toFixed(1)+'%',62,y+79,30,color,true)
 write(detail,205,y+56,12)
 rect(205,y+72,307,7,'#dee4e9');rect(205,y+72,307*rate,7,color)
 y+=132
 }
 if(ai)metric('AI 率',ai.headline_ai_prob,'AI 句子占比 '+(100*ai.ai_sentence_share).toFixed(1)+'%   ·   '+ai.n_flagged_sentences+' / '+ai.n_sentences+' 句',red)
 if(similarity)metric('查重率',similarity.overall_similarity,'重复字符数约 '+similarity.matched_chars+' / '+similarity.n_content_chars,green)
 write('如何阅读报告',44,y+35,16,ink,true)
 if(ai)write('AI 率表示整体 AI 写作概率，AI 句子占比表示达到判定阈值的句子比例。',44,y+68)
 if(similarity)write('查重率表示与参考库匹配的有效字符占比。文本相似可能源自规范引用或通用表达。',44,y+96)
 write('后续页面按提取的文本顺序展示标注，原文件的图片和版式未保留。',44,y+124)
 rect(44,696,507,60,'#fff1eb')
 write('当前为前端演示，未调用检测模型。请勿将示例分数或高亮用于学术判断。',60,731,11,red,true)
 await finish()
 function body(){
 start();write('原文标注',44,94,14,ink,true)
 if(ai){rect(322,82,14,14,'#afe6f2');write('疑似 AI 写作',342,94)}
 if(similarity){rect(439,82,14,14,'#ffe19a');write('重复片段',459,94)}
 y=135
 }
 body()
 let index=0,x=48
 const parts=text.match(/[^。！？.!?\n]+[。！？.!?]*|[。！？.!?]+|\n/g)||[]
 for(const part of parts){
 if(part==='\n'){y+=x===48?10:28;x=48;continue}
 const aiMark=ai && Math.floor((index+1)*ai.ai_sentence_share+0.5)>Math.floor(index*ai.ai_sentence_share+0.5)
 const color=aiMark?'#afe6f2':similarity&&index%8===1?'#ffe19a':null
 index++
 for(const word of part.match(/[A-Za-z0-9'-]{1,35}|./gu)||[]){
 font(12)
 const w=ctx.measureText(word).width
 if(x+w>548){x=48;y+=22}
 if(y>761){await finish();body();x=48}
 if(color)rect(x,y-13,w+.2,17,color)
 write(word,x,y,12)
 x+=w
 }
 }
 await finish()
 const a=document.createElement('a')
 a.href=URL.createObjectURL(new Blob([await pdf.save()],{type:'application/pdf'}))
 a.download='TextFlag_示例报告_'+name.replace(/\.[^.]+$/,'')+'.pdf'
 a.click()
 setTimeout(()=>URL.revokeObjectURL(a.href),30000)
}
