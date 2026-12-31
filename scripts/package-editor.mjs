// Run after both offline Compose builds and npm ci in web/dashboard.
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {createReadStream, copyFileSync, mkdirSync, readFileSync, readdirSync, writeFileSync} from 'node:fs'
import {basename, join, resolve} from 'node:path'
import {fileURLToPath} from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const auto = process.argv.includes('--auto')
const out = resolve(process.argv.slice(2).find(arg=>arg !== '--auto') ||
  join(root,auto ? 'dist/osc-editor-auto' : 'dist/osc-editor-v5'))
const docker = (...args) => execFileSync('docker',args,{encoding:'utf8',stdio:['ignore','pipe','inherit']})
const tag = auto ? 'editor-auto' : 'editor-v5'
const backend = 'osc-backend:'+tag
const vision = auto ? backend : backend+'-vision'
const dashboard = 'osc-dashboard:'+tag
const names = [backend, dashboard, auto ? 'osc-links:editor-auto' : vision]
const images = JSON.parse(docker('image','inspect',...names))
const platforms = new Set(images.map(im=>im.Os+'/'+im.Architecture))
if (platforms.size !== 1 || images.some(im=>im.Os !== 'linux' || !im.Config.User || im.Config.User==='root')) {
  throw Error('Expected three non-root Linux images for the same platform')
}
const run = (image,...args) => docker('run','--rm','--network','none','--pull','never',image,...args)
const copy = (file,dest=basename(file)) => copyFileSync(join(root,file),join(out,dest))
const write = (path,text) => writeFileSync(join(out,path),text,{flag:'wx'})
const modules = 'web/dashboard/node_modules/'
const deps = JSON.parse(readFileSync(join(root,'web/dashboard/package-lock.json'))).packages

mkdirSync(resolve(out,'..'),{recursive:true})
mkdirSync(out)
mkdirSync(join(out,'licenses'))
if(auto) copy('docs/web-auto-clip.md')
for (const path of ['docker-compose.offline.yml',auto ? 'docker-compose.auto.yml' : 'docker-compose.vision.yml','LICENSE',
                    'docs/web-editor-offline.md','scripts/editor-offline.ps1']) copy(path)
for (const file of readdirSync(join(root,'web/fonts'))) {
  if (file.endsWith('LICENSE.txt') || file==='README.md') copy('web/fonts/'+file,'licenses/'+file)
}
const notices = []
for (const [key,meta] of Object.entries(deps)) {
  if (!key || meta.dev) continue
  const pkg = key.replace(/^node_modules\//,'')
  const folder = modules+pkg
  const installed = JSON.parse(readFileSync(join(root,folder,'package.json')))
  if (installed.version !== meta.version) throw Error('Run npm ci in web/dashboard first')
  const file = readdirSync(join(root,folder)).find(x=>/^licen[cs]e(\.(md|txt))?$/i.test(x))
  if (file) copy(folder+'/'+file,'licenses/'+pkg.replaceAll('/','-')+'-LICENSE.txt')
  notices.push([pkg,meta.version,meta.license,meta.resolved,file || 'See package metadata'].join('\t'))
}
write('licenses/npm.tsv',notices.join('\n')+'\n')
for (const name of ['ffmpeg','libass9','libx264-164']) {
  write('licenses/'+name+'.txt',run(backend,'cat','/usr/share/doc/'+name+'/copyright'))
}
for (const [name,path] of Object.entries({
  numpy:'numpy-1.26.4.dist-info/LICENSE.txt',
  opencv:'opencv_python_headless-4.11.0.86.dist-info/LICENSE.txt',
  'opencv-third-party':'opencv_python_headless-4.11.0.86.dist-info/LICENSE-3RD-PARTY.txt',
})) write('licenses/'+name+'.txt',run(vision,'cat','/opt/detector/'+path))
const metadata = {
  images:names.map((name,i)=>({name,id:images[i].Id})), platform:[...platforms][0],
  ffmpeg:run(backend,'ffmpeg','-version').split('\n')[0],
  packages:run(backend,'python','-m','pip','freeze','--disable-pip-version-check').trim().split('\n'),
  fonts:run(backend,'cat','/opt/osc/assets/fonts.sha256').trim().split('\n'),
  detector:JSON.parse(run(vision,'python','-c',
    'import cv2, json; from web.api.editor import detection as d; assert d.available(); print(json.dumps(dict(name=d.MODEL,version=cv2.__version__,bytes=930127,sha256=d.MODEL_SHA256)))'))
}
if (auto) {
  metadata.models = run(backend, 'sha256sum', '/opt/whisper/model.bin',
    '/opt/ranker/model_quint8_avx2.onnx','/opt/ranker/tokenizer.json').trim().split('\n')
  metadata.linkPackages = run(names[2],'python','-m','pip','freeze','--disable-pip-version-check').trim().split('\n')
  write('licenses/models.txt',[
    'https://huggingface.co/Systran/faster-whisper-base/tree/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66',
    'https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42'
  ].join('\n')+'\n')
}
write('release.json',JSON.stringify(metadata,null,2)+'\n')
console.log('Saving '+metadata.platform+' to '+out)
if (auto) {
  docker('image','save','-o',join(out,'osc-editor-auto.tar'),...names)
} else {
  docker('image','save','-o',join(out,'osc-editor-v5.tar'),backend,dashboard)
  docker('image','save','-o',join(out,'osc-editor-v5-vision.tar'),vision)
}
const checksums = []
for (const file of readdirSync(out,{recursive:true,withFileTypes:true}).filter(e=>e.isFile())) {
  const path = join(file.parentPath,file.name)
  const hash = createHash('sha256')
  for await (const data of createReadStream(path)) hash.update(data)
  checksums.push(hash.digest('hex')+'  '+path.slice(out.length+1).replaceAll('\\','/'))
}
write('SHA256SUMS.txt',checksums.sort().join('\n')+'\n')
console.log('Verified build inputs and wrote '+checksums.length+' checksums.')
