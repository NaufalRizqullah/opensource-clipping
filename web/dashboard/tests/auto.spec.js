import {test,expect} from '@playwright/test'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'

const base=process.env.EDITOR_URL || 'http://127.0.0.1:5198'
const link=process.env.AUTO_TEST_LINK
const hash=b=>createHash('sha256').update(b).digest('hex')
test.use({viewport:{width:1366,height:820}})
if(process.env.EDITOR_CHANNEL) test.use({channel:process.env.EDITOR_CHANNEL})
test.setTimeout(360000)

test('auto clip: source to two independent edits, playback, saved export and download', async ({page,request,context,browser},testInfo)=>{
  const errors=[]
  page.on('pageerror',err=>errors.push(err.message))
  await context.route('**/*',route=>{
    const url=new URL(route.request().url())
    if(!/^https?:$/.test(url.protocol)||url.origin===new URL(base).origin)return route.continue()
    errors.push(url.origin)
    return route.abort()
  })
  const ready=await (await request.get(base+'/api/editor/ready')).json()
  expect(ready.offline && ready.capabilities.generation).toBe(true)
  await page.goto(base+'/')
  await page.locator('.sidebar').getByRole('link',{name:'Auto Clip',exact:true}).click()
  await page.getByLabel('Maksimal klip').fill('2')
  await page.getByLabel('Target durasi').fill(link?'10':'4')
  if(link){
    await page.getByRole('button',{name:'Link video'}).click()
    await page.locator('input[type=url]').fill(link)
    await page.getByLabel('Bahasa audio').selectOption('en')
  }else{
    const buffer=execFileSync('docker',['run','--rm','--network','none','--pull','never','osc-backend:editor-auto',
      'sh','-c','ffmpeg -loglevel error -f lavfi -i testsrc2=s=320x180:r=30:d=8 -c:v libx264 /tmp/test.mp4 && cat /tmp/test.mp4'])
    await page.getByRole('button',{name:'File lokal'}).click()
    await page.locator('input[name=file]').setInputFiles({name:'sumber.mp4',mimeType:'video/mp4',buffer})
    await page.locator('.auto-clip summary').click()
    const srt='1\n00:00:00,000 --> 00:00:04,000\nPagi kopi enak.\n\n2\n00:00:04,000 --> 00:00:08,000\nLangit malam tenang.'
    await page.locator('input[name=srt]').setInputFiles({name:'kata.srt',mimeType:'text/plain',buffer:Buffer.from(srt)})
    await page.getByLabel('Prioritaskan topik').fill('kopi')
    await page.getByLabel('Rasio hasil').selectOption('1:1')
  }
  await page.screenshot({path:testInfo.outputPath('auto.png')})
  await page.getByRole('button',{name:'Buat klip otomatis'}).click()
  await page.waitForURL(/\/job\/[a-f0-9]+$/)
  const id=new URL(page.url()).pathname.split('/')[2]
  console.log('Auto job',base,id,browser.version())
  const api=base+'/api/jobs/'+id
  const read=async path=>(await request.get(api+path)).json()
  await expect.poll(async()=> (await read('')).status,{intervals:[1200,2500],timeout:235000}).toMatch(/completed|failed|cancelled/)
  const job=await read('')
  expect(job.error).toBeFalsy()
  expect(job.status).toBe('completed')
  expect(job.clips.length).toBe(2)
  const edit=page.getByRole('link',{name:'Edit klip',exact:true})
  await expect(edit).toHaveCount(2,{timeout:12000})
  const paths=job.clips.map(c=>'/clips/'+c.metadata.editor_id)
  expect(new Set(paths).size).toBe(2)
  const before=await Promise.all(paths.map(p=>read(p+'/editor')))
  const original=await Promise.all(paths.map(async p=>hash(await (await request.get(api+p+'/media/original')).body())))
  const sourceHashes=await Promise.all(paths.map(async p=>hash(await (await request.get(api+p+'/source')).body())))
  expect(sourceHashes[0]).toBe(sourceHashes[1])
  const [a,b]=job.clips
  expect(a.end_time<=b.start_time || b.end_time<=a.start_time).toBe(true)
  for(const [i,p] of paths.entries()){
    const doc=before[i]
    expect(doc.source.available && doc.editable).toBe(true)
    expect(doc.draft.words.length).toBeGreaterThan(0)
    expect(doc.info.width).toBe(720)
    expect(doc.info.height).toBe(link?1280:720)
    expect(hash(await (await request.get(api+p+'/media/master')).body())).not.toBe(original[i])
    expect(await read(p+'/editor')).toEqual(doc)
    await edit.nth(i).click()
    await expect(page.getByRole('button',{name:'Mode aman'})).toHaveAttribute('aria-pressed','false')
    await page.getByRole('button',{name:'Bingkai',exact:true}).click()
    const play=page.getByTitle('Putar',{exact:true})
    await expect(play).toBeEnabled({timeout:60000})
    await expect(page.locator('.frame-picture video')).toHaveCount(1)
    await play.click()
    await expect.poll(()=>page.evaluate(()=>{
      const v=document.querySelector('.ed-video video'),s=document.querySelector('.frame-picture video')
      return v && s && !v.paused && v.currentTime>.25 && !s.paused && s.currentTime>.25
    })).toBe(true)
    await page.getByTitle('Jeda',{exact:true}).click()
    await page.getByRole('button',{name:'Subtitle',exact:true}).click()
    await page.locator('.ed-transcript span button').first().click()
    await page.getByLabel('Teks kata').fill('Tes-'+(i+1))
    await expect(page.getByText('Tersimpan')).toBeVisible({timeout:12000})
    await expect.poll(async()=>(await read(p+'/editor')).draft.words[0].text).toBe('Tes-'+(i+1))
    await page.getByRole('button',{name:'Ekspor MP4'}).click()
    await expect(page.getByText('Unduh versi ini')).toBeVisible({timeout:90000})
    const result=await read(p+'/editor')
    expect(result.active).toBeTruthy()
    const media=await request.get(api+p+'/media/'+result.active)
    expect(media.ok()).toBe(true)
    const body=await media.body()
    expect(body.subarray(4,8).toString()).toBe('ftyp')
    expect(hash(body)).not.toBe(original[i])
    expect(hash(await (await request.get(api+p+'/media/original')).body())).toBe(original[i])
    console.log('Clip',i+1,'words',doc.draft.words.length,'active',result.active,'bytes',body.length)
    await page.getByRole('link',{name:'Kembali ke klip'}).click()
    const card=page.locator('.clip-card').nth(i)
    const out=card.getByRole('link',{name:'Unduh ekspor'})
    await expect(out).toBeVisible({timeout:10000})
    const file=page.waitForEvent('download')
    await out.click()
    const saved=await file
    expect(await saved.failure()).toBeNull()
    const chunks=[]
    for await (const chunk of await saved.createReadStream())chunks.push(chunk)
    expect(hash(Buffer.concat(chunks))).toBe(hash(body))
  }
  await page.reload()
  await expect(page.getByRole('link',{name:'Unduh ekspor'})).toHaveCount(2)
  await page.screenshot({path:testInfo.outputPath('hasil.png'),fullPage:true})
  expect((await read(paths[0]+'/editor')).draft.words[0].text).toBe('Tes-1')
  expect(errors).toEqual([])
})
