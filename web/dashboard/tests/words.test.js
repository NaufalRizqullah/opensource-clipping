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
