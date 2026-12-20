/** Shared by the original Studio and its managed client. Labels are trusted UI strings. */
function renderStudioProgress(progress, label) {
  const steps = ['download', 'transcribe', 'analyze', 'metadata', 'render', 'done'];
  const stage = progress?.step || progress?.stage;
  const current = steps.indexOf(({ source: 'download', prepare: 'metadata', finalize: 'done' })[stage] || stage);
  const percent = Math.min(100, Math.max(0, Number(progress?.percent) || 0));
  document.getElementById('progress-percent').textContent = Math.round(percent) + '%';
  document.getElementById('progress-bar').style.width = percent + '%';
  document.getElementById('progress-steps').innerHTML = steps.map((key, i) => {
    const cls = i < current ? 'done' : i === current ? 'active' : '';
    return '<div class="progress-step ' + cls + '"><span class="step-dot"></span>' + label(key) + '</div>';
  }).join('');
}
