export async function request(url, data, {method, signal, type = 'json'} = {}) {
  const response = await fetch(url, {signal, method: method || (data ? 'POST' : 'GET'),
    ...(data && {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)})})
  if (!response.ok) {
    const {detail} = await response.json().catch(() => ({}))
    const message = Array.isArray(detail) ? detail[0]?.msg : detail
    throw Object.assign(new Error(message || 'Permintaan gagal. Coba lagi.'), {status: response.status})
  }
  return response[type]()
}
