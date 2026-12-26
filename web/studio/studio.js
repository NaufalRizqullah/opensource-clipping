'use strict';

const el = id => document.getElementById(id);
const text = (id, value) => { el(id).textContent = value; };
const show = (id, visible) => { el(id).hidden = !visible; };
const statuses = {
  queued: 'Mengantre', running: 'Diproses', completed: 'Selesai',
  partial: 'Sebagian', cancelled: 'Dibatalkan', failed: 'Gagal'
};
const stages = {
  queue: 'Mengantre', source: 'Memeriksa sumber', configure: 'Menyiapkan job',
  download: 'Video', transcribe: 'Transkripsi', analyze: 'Analisis', metadata: 'Metadata',
  prepare: 'Menyiapkan media', render: 'Render', finalize: 'Menyimpan hasil', done: 'Selesai'
};
const messages = {
  INSUFFICIENT_CREDITS: 'Kredit uji tidak cukup untuk durasi video atau batas reservasi URL.',
  STUDIO_NOT_INCLUDED: 'Akun marketplace tidak memiliki akses Studio.',
  JOB_EXPIRED: 'Job ini sudah dihapus atau kedaluwarsa. Buat permintaan baru.',
  DAILY_LIMIT: 'Kuota hari ini sudah habis. Coba lagi setelah kuota diperbarui.',
  INVALID_VIDEO: 'Video tidak terbaca. Pilih file MP4 yang valid.',
  SIZE_LIMIT: 'Ukuran video melebihi batas unggahan.',
  DURATION_LIMIT: 'Durasi video melebihi batas akun.',
  CLIP_LIMIT: 'Jumlah klip melebihi batas akun.',
  SOURCE_NOT_ALLOWED: 'Tautan ini belum disetujui untuk akun Anda.',
  SOURCE_REJECTED: 'Tautan tidak mengarah langsung ke video yang dapat diambil.',
  SOURCE_NOT_FOUND: 'Unggahan kedaluwarsa. Pilih kembali video Anda.',
  UPLOAD_BUSY: 'Unggahan lain sedang berjalan. Coba lagi sebentar.',
  QUEUE_FULL: 'Antrean penuh. Tunggu hingga ada pekerjaan yang selesai.',
  JOB_NOT_FOUND: 'Job sudah dihapus atau kedaluwarsa.',
  WORKER_INTERRUPTED: 'Proses terhenti. Klip yang berhasil disimpan tetap tersedia.',
  PROVIDER_CONFIG: 'Konfigurasi provider perlu diperiksa oleh pengelola Studio.',
  NO_HIGHLIGHTS: 'Tidak ditemukan bagian yang bisa dijadikan klip.',
  INVALID_REQUEST: 'Periksa kembali sumber dan pengaturan klip.',
};
const date = value => new Date(value * 1000).toLocaleString('id-ID',
  { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
const active = job => job && ['queued', 'running'].includes(job.status);
let session, selected, pending, timer, busy = false, historySize = 10, generation = 0;

function notice(message = '') {
  const id = session ? 'notice' : 'login-error';
  text(id, message);
  show(id, Boolean(message));
}

async function api(path, options = {}) {
  const nonce = session?.nonce;
  const response = await fetch('/api/v1/' + path, {
    ...options, credentials: 'same-origin', redirect: 'error',
    headers: { ...(nonce ? { 'X-Studio-Session': nonce } : {}), ...options.headers },
  });
  const data = response.status === 204 ? null : await response.json();
  if (!response.ok) {
    if (session && (response.status === 401 || data.detail === 'SESSION_CHANGED')) {
      location.reload();
    }
    throw new Error(messages[data.detail] || (response.status === 401 ? 'Kunci akses tidak valid.' :
      'Permintaan gagal. Silakan coba lagi.'), { cause: data.detail });
  }
  return data;
}

function report(error) {
  notice(error instanceof TypeError ? 'Koneksi terputus. Silakan coba lagi.' : error.message);
  if (session) el('notice').scrollIntoView({ block: 'nearest' });
}

function setQuota(quota) {
  session.quota = quota;
  el('meter').max = quota.limit;
  el('meter').value = quota.used;
  text('usage', quota.used + ' / ' + quota.limit + ' job');
  text('reset', 'Diperbarui ' + date(quota.resets_at) + ' waktu lokal');
  const credits = quota.credits;
  show('credits', credits?.mode === 'sandbox');
  if (credits?.mode === 'sandbox') {
    text('balance', credits.available + ' tersedia');
    text('held', credits.reserved + ' ditahan · ' + credits.spent + ' terpakai');
    text('credit-policy', '1 kredit per menit video, dibulatkan ke atas. Reservasi URL ' +
      Math.ceil(credits.max_seconds / 60) + ' kredit. Kredit kembali penuh jika job gagal atau dibatalkan.');
  }
  el('submit').disabled = quota.used >= quota.limit && !pending;
  if (!busy) text('submit', el('submit').disabled ? 'Kuota hari ini habis' : 'Buat klip');
}

function badge(node, job) {
  node.className = 'badge badge-' + job.status;
  node.textContent = active(job) && job.cancel_requested ? 'Menghentikan' : statuses[job.status];
}

function describe(job) {
  return (job.source_type === 'url' ? 'URL' : 'Unggahan') + ' · ' + job.aspect_ratio + ' · ' + date(job.created_at);
}

function make(tag, value, cls) {
  const node = document.createElement(tag);
  if (value) node.textContent = value;
  if (cls) node.className = cls;
  return node;
}

function historyList(data) {
  setQuota(data.quota);
  show('empty', !data.jobs.length);
  show('more', data.has_more);
  el('list').replaceChildren(...data.jobs.map(job => {
    const button = make('button');
    const row = make('span', '', 'row');
    const state = make('span');
    badge(state, job);
    row.append(make('span', 'Job #' + job.id.slice(0, 7)), state);
    button.append(row, make('small', describe(job)));
    button.setAttribute('aria-current', String(selected?.id === job.id));
    button.onclick = () => select(job);
    return button;
  }));
}

function clipCard(clip) {
  const article = make('article');
  const player = make('video');
  player.controls = true;
  player.preload = 'metadata';
  player.playsInline = true;
  player.src = clip.artifacts.video + '?preview=true';
  player.setAttribute('aria-label', 'Pratinjau klip ' + clip.rank);
  player.onerror = () => {
    player.replaceWith(make('p', 'Pratinjau tidak tersedia. Coba unduh video.', 'error'));
  };
  const row = make('div', '', 'row');
  const links = make('div', '', 'links');
  for (const [kind, title] of Object.entries({ video: 'Unduh MP4', subtitle: 'Subtitle', thumbnail: 'Thumbnail' })) {
    if (!clip.artifacts[kind]) continue;
    const link = make('a', title);
    link.href = clip.artifacts[kind];
    link.download = '';
    links.append(link);
  }
  row.append(make('h2', 'Klip ' + clip.rank), links);
  article.append(player, row);
  return article;
}

function display(job) {
  const changed = selected?.id !== job.id || selected?.status !== job.status;
  selected = job;
  show('create', !job);
  show('detail', !!job);
  if (!job) { el('clips').replaceChildren(); return; }
  text('job-title', 'Job #' + job.id.slice(0, 7));
  badge(el('badge'), job);
  text('summary', describe(job) + ' · ' + job.clips.length + ' klip');
  show('progress', active(job));
  if (active(job)) {
    text('stage', job.cancel_requested ? 'Menunggu proses berhenti' : stages[job.progress.stage] || 'Memproses');
    renderStudioProgress(job.progress, key => stages[key]);
  }
  show('problem', !!job.error);
  text('problem', messages[job.error] || (job.error ? 'Proses terganggu (' + job.error + ').' : ''));
  if (changed) el('clips').replaceChildren(...job.clips.map(clipCard));
  text('expiry', job.expires_at ? 'Tersedia hingga ' + date(job.expires_at) : '');
  el('action').disabled = active(job) && job.cancel_requested;
  text('action', active(job) ? 'Batalkan' : 'Hapus job');
}

async function refresh() {
  clearTimeout(timer);
  const version = ++generation;
  let running = true;
  try {
    const data = await api('jobs?limit=' + Math.min(historySize, 100));
    while (version === generation && data.has_more && data.jobs.length < historySize) {
      const limit = Math.min(100, historySize - data.jobs.length);
      const next = await api('jobs?limit=' + limit + '&offset=' + data.jobs.length);
      data.jobs.push(...next.jobs);
      data.has_more = next.has_more;
    }
    if (version !== generation) return;
    if (selected) {
      const job = data.jobs.find(item => item.id === selected.id) || await api('jobs/' + selected.id);
      if (version !== generation) return;
      display(job);
    }
    historyList(data);
    running = active(selected) || data.jobs.some(active);
  } catch (error) {
    if (version !== generation) return;
    if (error.cause === 'JOB_NOT_FOUND') display(null);
    report(error);
  } finally {
    if (version === generation) timer = setTimeout(refresh, running ? 1500 : 30000);
  }
}

function select(job) {
  notice();
  display(job);
  window.scrollTo(0, 0);
  refresh();
}

function enter(info) {
  session = info;
  show('welcome', false);
  show('workspace', true);
  text('account', info.owner);
  text('avatar', info.owner[0].toUpperCase());
  el('count').max = info.max_clips;
  const seconds = info.quota.credits?.max_seconds ?? info.max_seconds;
  const duration = seconds % 60 === 0 ? (seconds / 60) + ' menit' : seconds + ' detik';
  text('limits', 'MP4 · Maks. ' + Math.round(info.max_bytes / 1048576) + ' MiB · ' + duration);
  setQuota(info.quota);
  refresh();
}

el('login').onsubmit = async event => {
  event.preventDefault();
  const button = el('login').querySelector('button');
  button.disabled = true;
  const key = el('token').value.trim();
  el('token').value = '';
  notice();
  try {
    enter(await api('session', { method: 'POST', headers: { Authorization: 'Bearer ' + key } }));
  } catch (error) { report(error); }
  finally { button.disabled = false; }
};

el('logout').onclick = async () => {
  try {
    await api('session', { method: 'DELETE' });
    location.reload();
  } catch (error) { report(error); }
};
el('refresh').onclick = () => { notice(); refresh(); };
el('more').onclick = () => { historySize += 10; refresh(); };
el('back').onclick = () => select(null);
el('action').onclick = async () => {
  const cancel = active(selected);
  if (!confirm(cancel ? 'Batalkan pemrosesan ini?' : 'Hapus job dan semua hasilnya?')) return;
  const path = 'jobs/' + selected.id;
  try {
    if (cancel) select(await api(path + '/cancel', { method: 'POST' }));
    else { await api(path, { method: 'DELETE' }); select(null); }
  } catch (error) { report(error); }
};

function mode(remote) {
  el('local').setAttribute('aria-pressed', String(!remote));
  el('remote').setAttribute('aria-pressed', String(remote));
  show('drop', !remote);
  show('link', remote);
  el('file').disabled = remote;
  el('url').disabled = !remote;
  el('url').required = remote;
  pending = null;
  notice();
}
el('local').onclick = () => mode(false);
el('remote').onclick = () => mode(true);
el('minus').onclick = () => el('count').stepDown();
el('plus').onclick = () => el('count').stepUp();
function updateLayout() {
  const portrait = el('create').elements.ratio.value === '9:16';
  show('portrait-layout', portrait);
  el('gaming').disabled = el('gaming').hidden = !portrait || el('layout').value !== 'gaming-split';
  const face = el('top-percent');
  face.disabled = el('height-mode').value === 'auto';
  if (face.disabled) {
    text('gaming-share', 'Tinggi mengikuti webcam di setiap klip. Gameplay mengisi sisanya.');
    return;
  }
  text('gaming-share', face.value && face.validity.valid
    ? `Facecam ${face.valueAsNumber}% · Gameplay ${100 - face.valueAsNumber}%` : '');
}
el('top-percent').oninput = updateLayout;
el('height-mode').onchange = updateLayout;
el('layout').onchange = updateLayout;
for (const ratio of el('create').elements.ratio) ratio.onchange = updateLayout;
updateLayout();
el('subtitles').onchange = () => { el('use_karaoke_effect').disabled = !el('subtitles').checked; };
el('file').onchange = () => {
  text('filename', el('file').files[0]?.name || 'Pilih atau seret video ke sini');
  pending = null;
  notice();
};
el('create').onsubmit = async event => {
  event.preventDefault();
  if (busy) return;
  const file = el('file').disabled ? null : el('file').files[0];
  const options = { max_clips: Number(el('count').value), aspect_ratio: el('create').elements.ratio.value };
  if (!el('gaming').disabled) {
    options.layout = 'gaming-split';
    options.facecam_roi = el('facecam').value.trim() || 'auto';
    options.auto_facecam_height = el('height-mode').value === 'auto';
    const percent = el('top-percent').valueAsNumber;
    if (Number.isInteger(percent) && percent > 0 && percent < 100) options.top_ratio = percent / 100;
    options.game_crop = el('game-crop').value;
  }
  for (const input of el('create').querySelectorAll('[type=checkbox]')) {
    options[input.id] = !input.disabled && input.checked;
  }
  if (!file) options.url = el('url').value.trim();
  const signature = JSON.stringify(options);
  if (pending?.signature !== signature) pending = null;
  busy = true;
  el('options').disabled = true;
  notice();
  try {
    // Preserve both the uploaded reference and key across a lost POST response.
    if (!pending) {
      if (file) {
        if (file.size > session.max_bytes) throw new Error(messages.SIZE_LIMIT);
        text('submit', 'Mengunggah video…');
        const upload = await api('uploads', {
          method: 'POST', headers: { 'Content-Type': 'video/mp4' }, body: file,
        });
        options.upload_id = upload.upload_id;
      }
      pending = { signature, key: crypto.randomUUID(), options };
    }
    text('submit', 'Mengantrekan…');
    const result = await api('jobs', {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': pending.key },
      body: JSON.stringify(pending.options),
    });
    pending = null;
    el('file').value = '';
    el('url').value = '';
    el('file').onchange();
    select(await api('jobs/' + result.id));
  } catch (error) {
    if (error.cause) pending = null;
    report(error);
    refresh();
  } finally {
    el('options').disabled = false;
    busy = false;
    setQuota(session.quota);
  }
};

api('session').then(enter).catch(error => {
  if (error.cause !== 'SESSION_EXPIRED') report(error);
});

// Recheck the cookie if another tab switched users or the browser restored this page.
window.addEventListener('pageshow', event => { if (event.persisted) location.reload(); });
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && session) refresh();
});
