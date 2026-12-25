import {createIcons,CircleQuestionMark,FileUp,TextCursorInput,ScanLine,ChartNoAxesColumn,Download,ShieldCheck,X,AlignLeft,Files,LetterText} from 'lucide'
const $=s=>document.querySelector(s)
const icons={CircleQuestionMark,FileUp,TextCursorInput,ScanLine,ChartNoAxesColumn,Download,ShieldCheck,X,AlignLeft,Files,LetterText}
const input=$('textarea'),drop=$('#drop'),file=$('#file'),records=[]
const API_BASE=(window.TEXTFLAG_API_BASE||'').replace(/\/$/,'')
let selected,current,timer
function notice(message){
 clearTimeout(timer)
 $('#toast').textContent=message
 $('#toast').hidden=false
 timer=setTimeout(()=>$('#toast').hidden=true,4000)
}
function tab(text){
 drop.hidden=text
 $('#editor').hidden=!text
 $('#paste').classList.toggle('active',text)
 $('#upload').classList.toggle('active',!text)
 if(text) input.focus()
}
$('#upload').onclick=()=>tab(false)
$('#paste').onclick=()=>tab(true)
input.oninput=()=>$('#count').textContent=input.value.length.toLocaleString()+' 字符'
$('#clear').onclick=()=>{input.value='';input.oninput();input.focus()}
function choose(f){
 if(!f)return
 if(!/\.(pdf|docx|txt)$/i.test(f.name)||!f.size||f.size>20*1024**2)return notice('请选择 20 MB 以内的非空 DOCX、PDF 或 TXT 文件')
 selected=f
 $('#drop strong').textContent=f.name
 $('#drop p').textContent=(f.size/1024).toFixed(1)+' KB · 点击重新选择'
}
drop.onclick=()=>file.click()
file.onchange=()=>{choose(file.files[0]);file.value=''}
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')}
drop.ondragleave=()=>drop.classList.remove('over')
drop.ondrop=e=>{e.preventDefault();drop.ondragleave();choose(e.dataTransfer.files[0])}
async function read(f){
 if(/txt$/i.test(f.name))return f.text()
 const arrayBuffer=await f.arrayBuffer()
 if(/docx$/i.test(f.name)){
 const mammoth=await import('mammoth/mammoth.browser.js')
 return (await mammoth.default.extractRawText({arrayBuffer})).value
 }
 const pdf=await import('pdfjs-dist')
 pdf.GlobalWorkerOptions.workerSrc=(await import('pdfjs-dist/build/pdf.worker.min.mjs?url')).default
 const doc=await pdf.getDocument({data:arrayBuffer}).promise
 try{
 let text=''
 for(let i=1;i<=doc.numPages;i++){
 const page=await doc.getPage(i)
 text+=(await page.getTextContent()).items.map(x=>x.str+(x.hasEOL?'\n':'')).join('')+'\n'
 }
 return text
 }finally{await doc.destroy()}
}
// Preview adapter. Replace this function with the pipeline call.
function demo(name,text,ai=true,sim=true){
 const sentences=text.match(/[^。！？.!?\n]+[。！？.!?]*/g)?.filter(x=>x.trim())||[]
 const n=sentences.length
 const chars=text.replace(/\s/g,'').length
 const flagged=Math.round(n*.18)
 return {name,text,ai:ai?{headline_ai_prob:.324,ai_sentence_share:n?flagged/n:0,ai_sentence_share_50:n?flagged/n:0,n_flagged_sentences:flagged,n_sentences_ge_50:flagged,n_sentences:n,verdict_label:'Human'}:null,
 similarity:sim?{overall_similarity:.126,matched_chars:Math.round(chars*.126),n_content_chars:chars}:null}
}
const pct=n=>(n*100).toFixed(1)
function ring(n,label,color){
 return `<div class="ring"><svg viewBox="0 0 120 120" fill="none" stroke="${color}" stroke-width="10" style="stroke-width:10"><circle cx="60" cy="60" r="53" opacity=".15"/><circle cx="60" cy="60" r="53" stroke-linecap="round" pathLength="100" stroke-dasharray="${pct(n)} 100"/></svg><div>${pct(n)}<small>%</small><b>${label}</b></div></div>`
}
function row(icon,label,value){return `<div class="row"><i data-lucide="${icon}"></i>${label}<b>${value}</b></div>`}
function show(data){
 current=data
 const {ai:a,similarity:s}=data
 $('#metrics').innerHTML='<div class="charts">'+(a?ring(a.headline_ai_prob,'AI 平均概率','#ef5140'):'')+(s?ring(s.overall_similarity,'查重率','#35936b'):'')+'</div><div class="rows">'+
 (a?row('align-left','严格阈值命中占比',pct(a.ai_sentence_share)+'%')+row('letter-text','疑似 AI 句子',a.n_flagged_sentences+' / '+a.n_sentences+' 句')+row('align-left','概率≥50%句子占比',pct(a.ai_sentence_share_50??(a.n_sentences_ge_50!=null&&a.n_sentences?a.n_sentences_ge_50/a.n_sentences:0))+'%')+row('align-left','综合判定',a.verdict_label==='AI'?'倾向 AI 生成':a.verdict_label==='Mixed'?'混合/需复核':'暂未发现明显 AI 特征'):'')+
 (s?row('files','重复字符数',s.matched_chars.toLocaleString()+' / '+s.n_content_chars.toLocaleString()):'')+'</div>'
 createIcons({icons})
 $('#badge').textContent=data.report_url?'真实检测':(records.includes(data)?'本地记录':'示例数据')
 $('#download span').textContent=data.report_url?'下载检测报告':'下载示例报告'
}
show(demo('数字阅读与学习习惯.txt',`数字阅读与学习习惯
电子书改变了人们获取知识的方式。许多学生选择在通勤时阅读短文。移动设备使零散的阅读时间更加灵活。它们也带来了新的干扰。消息提醒常常打断读者的思路。
本次观察记录了两组学生一周内的阅读习惯。第一组学生阅读纸质书，第二组使用平板。两组使用的材料完全相同。研究者请学生写下他们记住的三个细节。纸质组更常提到插图所在的位置。
在访谈中，学生们也谈到了各自的习惯。有人喜欢在书页边缘写下问题。有人则更看重电子设备的检索功能。阅读体验与任务类型密切相关。查找术语时，搜索功能很有帮助。阅读长篇故事时，连续的时间更为重要。
因此，选择阅读媒介时可以先明确目的。需要集中注意力时，可以关闭通知。需要反复比较段落时，可以提前添加书签。后续研究将延长观察周期。还将记录阅读环境中可能存在的干扰因素。`))
$('#run').onclick=async()=>{
 const a=$('#ai').checked,s=$('#sim').checked,f=selected,p=drop.hidden
 if(!a&&!s)return notice('请至少选择一个检测项目')
 if(!p&&!f)return notice('请先上传文件或粘贴文本')
 $('#run').disabled=true
 $('#run span').textContent='正在检测…'
 try{
 const text=(p?input.value:await read(f)).trim()
 if(!text)return notice('未读取到正文，请粘贴文本或选择可复制文字的文档')
 const fd=new FormData()
 if(p)fd.append('text',input.value);else fd.append('file',f)
 fd.append('ai',String(a));fd.append('similarity',String(s))
 const resp=await fetch(`${API_BASE}/api/check`,{method:'POST',body:fd})
 if(!resp.ok){let msg='检测失败（'+resp.status+'）';try{const j=await resp.json();if(j&&j.detail)msg=String(j.detail)}catch(e){}throw new Error(msg)}
 const data=await resp.json()
 data.name=p?'粘贴文本.txt':f.name
 data.text=text
 records.unshift(data);records.splice(10)
 show(data)
 notice('检测完成 · PDF 报告可下载')
 $('.result').scrollIntoView({block:'nearest',behavior:'smooth'})
 }catch(e){console.error(e);notice(e instanceof TypeError?'后端未连接：请先启动本地后端或配置 API 地址':'检测失败：'+e.message)}
 finally{$('#run').disabled=false;$('#run span').textContent='开始检测'}
}
function modal(title,html){
 $('dialog h2').textContent=title
 $('#body').innerHTML=html
 $('dialog').showModal()
}
$('#close').onclick=()=>$('dialog').close()
$('#help').onclick=()=>modal('使用帮助','<b>连接检测后端后显示真实分数与 PDF 报告。</b><p>上传含可复制文字的 PDF、DOCX、TXT，或直接粘贴中英文文本。扫描件需先做文字识别。</p><p>AI 平均概率是 token 加权平均分；严格阈值命中占比是达到严格判定阈值的句子比例；概率≥50%句子占比用于观察大量处于中间区间的句子。综合判定同时看这三项，平均概率达到 50% 时不会再判为暂未发现明显 AI 特征。查重率表示匹配字符占有效字符的比例。</p><p>完整标注见下载的 PDF 报告。</p><p>检测记录仅保留本页最近 10 次，刷新即清空。</p>')
$('#historyBtn').onclick=()=>{
 modal('检测记录',records.length?'仅显示本次打开页面后的检测记录。':'暂无记录，完成一次检测后可在此查看。')
 records.forEach((d,i)=>{
 const el=document.createElement('button')
 el.textContent=(i+1)+'. '+d.name+' · '+d.text.length+' 字符'
 el.onclick=()=>{show(d);$('dialog').close();$('.result').scrollIntoView({block:'nearest'});notice('检测记录 · '+d.name)}
 $('#body').append(el)
 })
}
$('#home').onclick=()=>window.scrollTo({top:0,behavior:'smooth'})
$('#download').onclick=async()=>{
 const data=current
 if(data&&data.report_url){
  const a=document.createElement('a')
  a.href=API_BASE+data.report_url
  a.download='TextFlag_'+(data.report_id||'report')+'.pdf'
  a.click()
  return
 }
 $('#download').disabled=true
 $('#download span').textContent='生成中…'
 try{await (await import('./report.js')).save(data)}
 catch(e){console.error(e);notice('PDF 生成失败，请重试')}
 finally{$('#download').disabled=false;$('#download span').textContent=data&&data.report_url?'下载检测报告':'下载示例报告'}
}
