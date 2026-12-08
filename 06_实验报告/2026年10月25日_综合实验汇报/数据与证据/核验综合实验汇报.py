from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
from pypdf import PdfReader
import json,csv,hashlib,shutil
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'06_实验报告/2026年10月25日_综合实验汇报'
QA=ROOT/'05_实验结果/记录/2026年10月25日_综合汇报核验'; QA.mkdir(exist_ok=True)
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.ids=[];self.scripts=[];self.script=False
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id' in a:self.ids.append(a['id'])
  for key in ['src','href']:
   if key in a:self.links.append(a[key])
  if tag=='script':self.script=True
  if tag=='img':assert a.get('alt')
 def handle_endtag(self,tag):
  if tag=='script':self.script=False
 def handle_data(self,data):
  if self.script:self.scripts.append(data)
p=Parser();p.feed((OUT/'综合实验汇报.html').read_text(encoding='utf-8'))
assert len(p.ids)==len(set(p.ids))
for link in p.links:
 if link.startswith('#'):assert link[1:] in p.ids,link
 else:assert (OUT/unquote(link)).is_file(),link
pdf=PdfReader(OUT/'综合实验汇报.pdf');texts=[page.extract_text() for page in pdf.pages]
assert len(pdf.pages)==18
assert all(len(t)>80 and '\ufffd' not in t for t in texts)
assert '127,059' in texts[0] and '6,542' in texts[0]
(QA/'PDF文字抽取.txt').write_text('\n\n'.join(texts),encoding='utf-8')
script='\n'.join(p.scripts)
(QA/'网页交互逻辑.js').write_text(script,encoding='utf-8')
test=r'''const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[2],'utf8');
const elements={};for(const id of ['#exp','#metric','#metrics','#galleryFilter'])elements[id]={value:id==='#metric'?'PSNR':'全部',innerHTML:'',handlers:{},addEventListener(k,f){this.handlers[k]=f;}};
const gallery=[{dataset:{group:'五任务'},hidden:false},{dataset:{group:'CDD'},hidden:false}];
const over={style:{}};const slider={value:50,handlers:{},addEventListener(k,f){this.handlers[k]=f;},closest(){return {querySelector(){return over;}}}};
const document={querySelector(s){assert(elements[s],s);return elements[s]},querySelectorAll(s){if(s==='#exp,#metric')return [elements['#exp'],elements['#metric']];if(s==='input[type=range]')return [slider];if(s==='.sample[data-group]')return gallery;throw Error(s)}};
const ctx=vm.createContext({document});vm.runInContext(source,ctx);
assert.equal((elements['#metrics'].innerHTML.match(/<tr>/g)||[]).length,34);
elements['#exp'].value='五任务';elements['#metric'].value='SSIM';elements['#metric'].handlers.change();assert.equal((elements['#metrics'].innerHTML.match(/<tr>/g)||[]).length,8);assert(elements['#metrics'].innerHTML.includes('0.7783'));
elements['#galleryFilter'].handlers.change({target:{value:'CDD'}});assert(gallery[0].hidden&&!gallery[1].hidden);
slider.value=75;slider.handlers.input();assert.equal(over.style.clipPath,'inset(0 25% 0 0)');
console.log(JSON.stringify({status:'PASS',tableRows:33,fiveTaskSSIMFilter:true,galleryFilter:true,imageSliderLogic:true,note:'DOM桩逻辑测试，非浏览器实际交互测试'}));'''
(QA/'网页交互自检.cjs').write_text(test,encoding='utf-8')
proof={'状态':'PASS','PDF页数':len(pdf.pages),'PDF每页文字可提取':True,'HTML本地链接核验数':len(p.links),'HTML重复ID':False,'PDF视觉检查':'18页已渲染，逐页总览检查，并检查主要图表和图像细节','浏览器实际预览':'未执行成功：内置浏览器安全策略拒绝file协议，使用静态链接检查和独立逻辑测试；PDF已渲染检查'}
(OUT/'数据与证据/版式与文件核验.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(proof,ensure_ascii=False))
