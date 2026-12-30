import test from 'node:test'
import assert from 'node:assert/strict'
import { insert, split, merge, clock } from '../src/editor/words.js'
import { program, toSource, removeRange, snapToWord } from '../src/editor/cuts.js'

test('manual insertion respects available time and neighbors', () => {
  const old = insert([], 1200, 2000, 'Tetap')
  const next = insert(old, 0, 2000, 'Satu dua tiga')
  assert.deepEqual(next.map(w => w.start),[0,400,800,1200])
  assert.deepEqual(next[3],old[0])
  assert.throws(() => insert(next,900,2000,'Overlap'))
  assert.equal(clock(61001),'01:01.001')
})
test('splitting and rejoining preserve the exact original boundaries', () => {
  const [word] = insert([],33,1000,'Halo!')
  const [a,b] = split(word,2)
  assert.equal(a.end,b.start)
  assert.notEqual(a.id,b.id)
  assert.ok(a.estimated && b.estimated)
  assert.deepEqual(merge(a,b),{...word,estimated:true})
})

test('program and source clocks on half-open joins with 45 intro frames',()=>{
  const a={id:'a',first:300,stop:360}, b={id:'b',first:420,stop:480}
  const parts=program([a,b],45)
  assert.equal(toSource(parts,44),undefined)
  assert.deepEqual(toSource(parts,105),{id:'b',frame:420})
  assert.deepEqual(toSource(parts,120),{id:'b',frame:435})
  assert.equal(toSource(parts,165),undefined)
})

test('trim range, independent IDs and bounded word snapping',()=>{
  const a={id:'a',first:300,stop:360}
  const result=removeRange([a],0,315,330)
  assert.deepEqual(result.cuts.map(c=>[c.first,c.stop]),[[300,315],[330,360]])
  assert.equal(result.copies[result.cuts[1].id],'a')
  assert.equal(snapToWord(314,[{start:10500,end:10800}],'first'),315)
  assert.equal(snapToWord(307,[{start:10500,end:10800}],'first'),307)
  assert.throws(()=>removeRange([a],0,300,360))
})

import { center, contained, drag, parseBox, ratios, sourcePoint, upright } from '../src/editor/framing.js'

test('portrait rotation, proxy letterbox and pixel round trip after resize',()=>{
  const size=upright({width:1920,height:1080,rotation:270})
  assert.deepEqual(size,[1080,1920])
  for (const [w,h] of [[683,342],[314,692],[150,207]]) {
    const rect=contained(w,h,540,960)
    assert.deepEqual(sourcePoint(0,0,rect,size),[0,0])
    assert.deepEqual(sourcePoint(w,h,rect,size),size)
    const [x,y]=[471,1203]
    assert.deepEqual(sourcePoint(rect.left+x*rect.width/size[0],rect.top+y*rect.height/size[1],rect,size),[x,y])
  }
})

test('crop keeps aspect at all corners, facecam can touch edges',()=>{
  for (const ratio of ratios) for (const size of [[1080,1920],[1920,1080]]) {
    const crop=center(size,ratio)
    for (const corner of ['nw','ne','se','sw']) {
      const adjusted=drag(crop,corner,-250,500,size,ratio)
      assert.deepEqual(parseBox(adjusted.join(':'),size,ratio),adjusted)
    }
  }
  assert.deepEqual(drag([0,0,100,80],null,400,600,[320,180]),[220,100,100,80])
  assert.equal(parseBox('221:100:100:80',[320,180]),null)
})

import { moveLayer, reorder, introFrames, defaults } from '../src/editor/composition.js'

test('drag, trim and reorder inserts without changing the source layer',()=>{
  const item={first:15,stop:45,offset:2}
  assert.deepEqual(moveLayer(item,undefined,90,60),{first:30,stop:60,offset:2})
  assert.deepEqual(moveLayer(item,'start',-10,60),{first:13,stop:45,offset:0})
  assert.equal(moveLayer(item,'start',5,60).offset,7)
  assert.equal(moveLayer(item,'end',-100,60).stop,16)
  assert.deepEqual(reorder(['a','b','c'],2,-1),['a','c','b'])
  assert.equal(item.first,15)
})

test('intro includes the last flash and half-second narration tail',()=>{
  const initial={source:{intro:60},info:{parts:[{kind:'voiceover',offset:1500}]}}
  const c=defaults(initial)
  assert.deepEqual(introFrames(c,initial,[]),{hook:45,narration:15,total:60})
  c.voice='song'
  c.opening={mode:'v2',transition:'flash',frames:4,clips:[{first:40,stop:70},{first:1,stop:61}]}
  assert.deepEqual(introFrames(c,initial,[{id:'song',duration:1001}]),{hook:98,narration:46,total:144})
  c.opening.transition='none'
  c.voice='off'
  assert.equal(introFrames(c,initial,[]).total,90)
})
