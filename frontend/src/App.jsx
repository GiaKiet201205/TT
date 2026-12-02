import { useEffect, useMemo, useRef, useState } from 'react'
import './style.css'

const W = 6.1
const L = 13.4
const COL = ['#f59e0b', '#ec4899', '#14b8a6', '#6366f1']
const PREBUFFER_FRAMES = 120
const RESUME_FRAMES = 60
const autoPausedRef = useRef(false)

const SEG = [
  [0, 0, W, 0], [W, 0, W, L], [W, L, 0, L], [0, L, 0, 0],
  [0.46, 0, 0.46, L], [5.64, 0, 5.64, L], [0, 6.7, W, 6.7],
  [0, 4.72, W, 4.72], [0, 8.68, W, 8.68], [3.05, 0, 3.05, 4.72],
  [3.05, 8.68, 3.05, L], [0, 0.76, W, 0.76], [0, 12.64, W, 12.64],
]

const CW = 200
const CH = 406
const PAD = 14
const S = (CW - 2 * PAD) / W
const px = (x, y) => [PAD + x * S, PAD + y * S]
const f1 = n => (n || 0).toFixed(1)

const rc = document.createElement('canvas')
rc.width = 256
rc.height = 1
{
  const x = rc.getContext('2d')
  const gr = x.createLinearGradient(0, 0, 256, 0)
  ;[
    [0, 'rgba(47,91,255,0)'],
    [0.25, 'rgba(47,91,255,.8)'],
    [0.5, '#2fb36a'],
    [0.75, '#ffd43b'],
    [1, '#e03131'],
  ].forEach(([o, c]) => gr.addColorStop(o, c))
  x.fillStyle = gr
  x.fillRect(0, 0, 256, 1)
}
const RAMP = rc.getContext('2d').getImageData(0, 0, 256, 1).data

function drawBase(g, mode) {
  g.fillStyle = '#e3eaef'
  g.fillRect(0, 0, CW, CH)
  const [a, b] = mode === 'single' ? [0.46, 5.64] : [0, W]
  const [x1, y1] = px(a, 0)
  const [x2, y2] = px(b, L)
  g.fillStyle = '#f7fafc'
  g.fillRect(x1, y1, x2 - x1, y2 - y1)
}

function drawLines(g) {
  g.strokeStyle = '#0e1a2b'
  SEG.forEach(([a, b, c, d], i) => {
    g.lineWidth = i === 6 ? 3 : 1
    g.beginPath()
    g.moveTo(...px(a, b))
    g.lineTo(...px(c, d))
    g.stroke()
  })
}

function Mini({ meta, frame, rallies, t }) {
  const ref = useRef()
  useEffect(() => {
    if (!meta || !ref.current) return
    const g = ref.current.getContext('2d')
    drawBase(g, meta.mode)
    drawLines(g)
    rallies.forEach(q => {
      const l = q.landing
      if (l && q.end <= t) {
        const [a, b] = px(l.x, l.y)
        g.strokeStyle = l.in ? '#12935a' : '#d93a42'
        g.lineWidth = 2.5
        g.beginPath()
        g.moveTo(a - 5, b - 5)
        g.lineTo(a + 5, b + 5)
        g.moveTo(a + 5, b - 5)
        g.lineTo(a - 5, b + 5)
        g.stroke()
      }
    })
    frame?.p?.forEach((q, k) => {
      const [a, b] = px(q[0], q[1])
      g.fillStyle = COL[k]
      g.beginPath()
      g.arc(a, b, 9, 0, 7)
      g.fill()
      g.fillStyle = '#fff'
      g.font = '600 11px sans-serif'
      g.textAlign = 'center'
      g.fillText(k + 1, a, b + 4)
    })
  }, [meta, frame, rallies, t])
  return <canvas ref={ref} width={CW} height={CH} />
}

function Heat({ meta, framesRef, heatStep, sel }) {
  const ref = useRef()
  useEffect(() => {
    if (!meta || !ref.current) return
    const g = ref.current.getContext('2d')
    drawBase(g, meta.mode)
    const tmp = document.createElement('canvas')
    tmp.width = CW
    tmp.height = CH
    const y = tmp.getContext('2d')
    const list = framesRef.current
    for (let n = 0; n < list.length; n += 2) {
      const f = list[n]
      if (!f?.p) continue
      f.p.forEach((q, i) => {
        if (sel !== 'all' && +sel !== i) return
        const [a, b] = px(q[0], q[1])
        const gr = y.createRadialGradient(a, b, 0, a, b, 22)
        gr.addColorStop(0, 'rgba(0,0,0,.08)')
        gr.addColorStop(1, 'rgba(0,0,0,0)')
        y.fillStyle = gr
        y.fillRect(a - 22, b - 22, 44, 44)
      })
    }
    const img = y.getImageData(0, 0, CW, CH)
    const D = img.data
    let m = 1
    for (let i = 3; i < D.length; i += 4) m = Math.max(m, D[i])
    for (let i = 0; i < D.length; i += 4) {
      const a = ((D[i + 3] / m) * 255) | 0
      D[i] = RAMP[a * 4]
      D[i + 1] = RAMP[a * 4 + 1]
      D[i + 2] = RAMP[a * 4 + 2]
      D[i + 3] = RAMP[a * 4 + 3] * 0.9
    }
    y.putImageData(img, 0, 0)
    g.drawImage(tmp, 0, 0)
    drawLines(g)
  }, [meta, framesRef, heatStep, sel])
  return <canvas ref={ref} width={CW} height={CH} />
}

export default function App() {
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState('')
  const [mode, setMode] = useState('double')
  const [status, setStatus] = useState('idle')
  const [meta, setMeta] = useState(null)
  const [hits, setHits] = useState([])
  const [rallies, setRallies] = useState([])
  const [activeRally, setActiveRally] = useState(null)
  const [players, setPlayers] = useState([])
  const [setMaxKmh, setSetMaxKmh] = useState(0)
  const [buffered, setBuffered] = useState(0)
  const [err, setErr] = useState('')
  const [t, setT] = useState(0)
  const [sel, setSel] = useState('all')

  const vRef = useRef()
  const ovRef = useRef()
  const wsRef = useRef()
  const framesRef = useRef([])
  const startedPlayRef = useRef(false)
  const metaRef = useRef(null)
  const statusRef = useRef('idle')
  const hitsRef = useRef([])

  metaRef.current = meta
  statusRef.current = status
  hitsRef.current = hits

  const stopStream = () => {
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
  }

  const resetAll = () => {
    stopStream()
    if (url) URL.revokeObjectURL(url)
    framesRef.current = []
    startedPlayRef.current = false
    setFile(null)
    setUrl('')
    setMeta(null)
    setHits([])
    setRallies([])
    setActiveRally(null)
    setPlayers([])
    setSetMaxKmh(0)
    setBuffered(0)
    setErr('')
    setT(0)
    setStatus('idle')
  }

  const startAutoStream = async (videoFile, selectedMode) => {
    stopStream()
    framesRef.current = []
    startedPlayRef.current = false
    setMeta(null)
    setHits([])
    setRallies([])
    setActiveRally(null)
    setPlayers([])
    setSetMaxKmh(0)
    setBuffered(0)
    setErr('')
    setStatus('detecting')

    const fd = new FormData()
    fd.append('file', videoFile)
    fd.append('mode', selectedMode)

    try {
      const resp = await fetch('/api/upload', { method: 'POST', body: fd })
      if (!resp.ok) throw new Error('Tai tep video that bai')
      const { id } = await resp.json()

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const ws = new WebSocket(`${proto}//${window.location.host}/ws/stream/${id}`)
      wsRef.current = ws

      ws.onmessage = ev => {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'init') {
          setMeta(msg)
          setStatus('streaming')
        } else if (msg.type === 'court_update') {
          setMeta(prev => (prev ? { ...prev, lines: msg.lines, play: msg.play, corners: msg.corners, courtSource: msg.courtSource } : prev))
        } else if (msg.type === 'frames') {
          const items = msg.items || []
          const newHits = []
          let lastItem = null

          for (let i = 0; i < items.length; i++) {
            const it = items[i]
            framesRef.current[it.idx] = { p: it.p, s: it.s }
            if (it.s) {
  for (let back = 2; back <= 6; back++) {
    const prevIdx = it.idx - back
    if (prevIdx < 0) break
    const prevS = framesRef.current[prevIdx]?.s
    if (!prevS) continue
    if (prevS[2] === it.s[2]) {
      const dist = Math.hypot(it.s[0] - prevS[0], it.s[1] - prevS[1])
      if (dist < 110 * back) {
        for (let k = prevIdx + 1; k < it.idx; k++) {
          if (framesRef.current[k] && !framesRef.current[k].s) {
            const t = (k - prevIdx) / back
            framesRef.current[k].s = [
              Math.round(prevS[0] + (it.s[0] - prevS[0]) * t),
              Math.round(prevS[1] + (it.s[1] - prevS[1]) * t),
              it.s[2],
            ]
          }
        }
      }
    }
    break
  }
}
            if (it.newHit) newHits.push(it.newHit)
            lastItem = it
          }

          const len = framesRef.current.length
          if (newHits.length > 0) {
            setHits(prev => [...prev, ...newHits])
          }
          if (lastItem && len % 9 === 0) {
            setBuffered(len)
            setPlayers(lastItem.players)
            setRallies(lastItem.rallies)
            setActiveRally(lastItem.activeRally)
            setSetMaxKmh(lastItem.setMaxKmh)
          }
          if (!startedPlayRef.current && len >= PREBUFFER_FRAMES && vRef.current) {
            startedPlayRef.current = true
            vRef.current.play().catch(() => {})
          }
        } else if (msg.type === 'done') {
          setBuffered(framesRef.current.length)
          setHits(msg.hits)
          setRallies(msg.rallies)
          setActiveRally(null)
          setSetMaxKmh(msg.setMaxKmh)
          setStatus('done')
          if (!startedPlayRef.current && vRef.current) {
            startedPlayRef.current = true
            vRef.current.play().catch(() => {})
          }
        } else if (msg.type === 'error') {
          setErr(msg.error)
          setStatus('error')
        }
      }

      ws.onerror = () => {
        setErr('Mat ket noi WebSocket toi may chu phan tich')
        setStatus('error')
      }
    } catch (e) {
      setErr('Khong the ket noi may chu: ' + e.message)
      setStatus('error')
    }
  }

  const pick = e => {
    const f = e.target.files[0]
    if (!f) return
    setFile(f)
    setUrl(URL.createObjectURL(f))
    startAutoStream(f, mode)
  }

  useEffect(() => () => stopStream(), [])

  const go = s => {
    if (!vRef.current) return
    vRef.current.currentTime = Math.max(0, s - 1)
    vRef.current.play().catch(() => {})
  }

  useEffect(() => {
    let active = true
    let handleId = null
    const el = vRef.current

    const renderOverlay = mediaTime => {
      const c = ovRef.current
      const curMeta = metaRef.current
      const curStatus = statusRef.current

      if (el && c && el.videoWidth && curMeta) {
        if (c.width !== el.videoWidth) {
          c.width = el.videoWidth
          c.height = el.videoHeight
        }
        const nowT = typeof mediaTime === 'number' ? mediaTime : el.currentTime
        const idx = Math.max(0, Math.floor(nowT * curMeta.fps + 0.25))
        const list = framesRef.current

        // if (curStatus === 'streaming' && !el.paused && idx >= list.length - 3) {
        //   el.pause()
        // } else if (curStatus === 'streaming' && el.paused && startedPlayRef.current && idx < list.length - RESUME_FRAMES) {
        //   el.play().catch(() => {})
        // }

        const fr = list[Math.min(idx, Math.max(0, list.length - 1))]
        const g = c.getContext('2d')
        const lw = Math.max(2, c.width / 640)
        g.clearRect(0, 0, c.width, c.height)
        g.lineWidth = lw

        const seg = (a, b, x, y) => {
          g.beginPath()
          g.moveTo(a, b)
          g.lineTo(x, y)
          g.stroke()
        }

        curMeta.lines.forEach(([a, b, x, y], k) => {
          g.strokeStyle = k === 6 ? '#fff' : 'rgba(255,255,255,.5)'
          g.lineWidth = k === 6 ? lw * 1.6 : lw * 0.7
          seg(a, b, x, y)
        })

        g.strokeStyle = '#c8f169'
        g.lineWidth = lw * 1.4
        g.beginPath()
        curMeta.play.forEach((p, k) => (k ? g.lineTo(...p) : g.moveTo(...p)))
        g.closePath()
        g.stroke()

        fr?.p?.forEach((q, k) => {
          g.strokeStyle = COL[k]
          g.lineWidth = lw * 1.6
          g.beginPath()
          g.ellipse(q[2], q[3], lw * 16, lw * 6, 0, 0, 7)
          g.stroke()
          g.fillStyle = COL[k]
          g.font = `700 ${lw * 11}px sans-serif`
          g.fillText('P' + (k + 1), q[2] - lw * 8, q[3] - lw * 12)
        })

        g.strokeStyle = 'rgba(250, 204, 21, 0.9)'
        g.lineWidth = lw * 2.0
        g.beginPath()
let prevS = null
let prevJ = -1
g.beginPath()
for (let j = Math.max(0, idx - 14); j <= Math.min(idx, list.length - 1); j++) {
  const s = list[j]?.s
  if (!s) continue
  const gap = prevJ >= 0 ? j - prevJ : 1
  if (prevS && prevS[2] === s[2] && gap <= 4 && Math.hypot(s[0] - prevS[0], s[1] - prevS[1]) < 110 * gap) {
    g.lineTo(s[0], s[1])
  } else {
    g.moveTo(s[0], s[1])
  }
  prevS = s
  prevJ = j
}
g.stroke()

        const activeS = list[idx]?.s
        if (activeS) {
          g.strokeStyle = '#facc15'
          g.lineWidth = lw * 1.8
          g.beginPath()
          g.arc(activeS[0], activeS[1], lw * 8, 0, 7)
          g.stroke()

          g.fillStyle = '#ffffff'
          g.beginPath()
          g.arc(activeS[0], activeS[1], lw * 3.5, 0, 7)
          g.fill()
        }

        const h = hitsRef.current.find(item => Math.abs(item.t - nowT) < 0.28)
        if (h) {
          g.fillStyle = COL[h.p]
          g.font = `700 ${lw * 22}px sans-serif`
          g.fillText('CHẠM · P' + (h.p + 1), lw * 14, lw * 30)
        }
        setT(prev => (Math.abs(prev - nowT) > 0.1 ? nowT : prev))
      }
    }

    if (el && typeof el.requestVideoFrameCallback === 'function') {
      const onFrame = (_now, metadata) => {
        if (!active) return
        renderOverlay(metadata.mediaTime)
        handleId = el.requestVideoFrameCallback(onFrame)
      }
      handleId = el.requestVideoFrameCallback(onFrame)
      return () => {
        active = false
        if (handleId !== null) el.cancelVideoFrameCallback(handleId)
      }
    }

    const loop = () => {
      if (!active) return
      renderOverlay()
      handleId = requestAnimationFrame(loop)
    }
    loop()
    return () => {
      active = false
      if (handleId !== null) cancelAnimationFrame(handleId)
    }
  }, [url])

  const live = useMemo(() => {
    const allRallies = activeRally ? [...rallies, activeRally] : rallies
    const curRally = allRallies.find(item => t >= item.start && t <= item.end)
    const rallyHits = curRally ? hits.filter(x => x.t >= curRally.start && x.t <= t) : []
    const lastSpeedHit = [...hits].filter(x => x.t <= t && x.kmh).pop()
    const count = mode === 'single' ? 2 : 4

    return {
      rallyHitsTotal: rallyHits.length,
      perPlayerRally: Array.from({ length: count }, (_, i) => rallyHits.filter(x => x.p === i).length),
      perPlayerMatch: Array.from({ length: count }, (_, i) => hits.filter(x => x.t <= t && x.p === i).length),
      kmh: lastSpeedHit?.kmh || 0,
      rt: curRally ? Math.max(0, t - curRally.start) : 0,
    }
  }, [hits, rallies, activeRally, t, mode])

  const curFrame = meta
    ? framesRef.current[Math.min(Math.max(0, Math.floor(t * meta.fps + 0.25)), Math.max(0, framesRef.current.length - 1))]
    : null
  const dur = vRef.current?.duration || (meta ? meta.totalFrames / meta.fps : 1)
  const progPct = meta ? Math.min(100, (buffered / Math.max(1, meta.totalFrames)) * 100) : 0
  const heatStep = Math.floor(buffered / 30)

  const stepIndex = !file ? 0 : status === 'detecting' ? 1 : status === 'streaming' ? 2 : 3
  const statusText =
    status === 'detecting'
      ? 'Đang nhận diện sân và nạp bộ đệm khung hình ban đầu...'
      : status === 'streaming'
        ? `Đang phát và phân tích trực tuyến (${Math.round(progPct)}%)...`
        : status === 'done'
          ? `Hoàn tất phân tích toàn bộ video (nguồn nhận diện sân: ${meta?.courtSource || 'auto'}).`
          : 'Chọn chế độ đánh đơn hoặc đánh đôi trước khi tải video lên hệ thống.'

  const playerIndexes = mode === 'single' ? [0, 1] : [0, 1, 2, 3]
  const modeLabel = mode === 'double'
    ? 'Đánh đôi · P1, P2 sân gần · P3, P4 sân xa'
    : 'Đánh đơn · P1 sân gần · P2 sân xa'

  return (
    <>
      <div className="top">
        <div className="brand">Rally<i>Lab</i></div>
        <div className="steps">
          {['Chọn chế độ & video', 'Nhận diện sân', 'Phát trực tuyến', 'Hoàn tất'].map((s, i) => (
            <span key={s} className={i === stepIndex ? 'on' : ''}>{s}</span>
          ))}
        </div>
      </div>
      <div className="grid">
        <div>
          <div className="card">
            {!file ? (
              <>
                <div className="bar" style={{ marginTop: 0, marginBottom: 12 }}>
                  <span className="seg">
                    <button className={mode === 'double' ? 'on' : ''} onClick={() => setMode('double')}>Đánh đôi (P1-P4)</button>
                    <button className={mode === 'single' ? 'on' : ''} onClick={() => setMode('single')}>Đánh đơn (P1-P2)</button>
                  </span>
                </div>
                <label className="drop">
                  <input type="file" accept="video/*" hidden onChange={pick} />
                  <div><b>Thả video trận đấu vào đây</b>chế độ đã chọn: {mode === 'double' ? 'Đánh đôi' : 'Đánh đơn'}</div>
                </label>
              </>
            ) : (
              <>
                <div className="stage">
                  <video ref={vRef} src={url} controls muted playsInline />
                  <canvas ref={ovRef} className="ov through" />
                </div>
                {hits.length > 0 && (
                  <div className="tl" title="Mỗi vạch là một lần chạm cầu">
                    {hits.map(h => (
                      <b key={h.i} style={{ left: `${(h.t / dur) * 100}%`, background: COL[h.p] }} onClick={() => go(h.t)} />
                    ))}
                  </div>
                )}
                <div className="bar">
                  <button className="btn" onClick={resetAll}>Chọn lại chế độ / video mới</button>
                  <span className="tag in">{modeLabel}</span>
                </div>
              </>
            )}
            <div className="note">
              {statusText}
              {(status === 'detecting' || status === 'streaming') && (
                <div className="prog"><i style={{ width: `${progPct}%` }} /></div>
              )}
            </div>
            {err && <div className="note err">{err}</div>}
          </div>
        </div>
        <div>
          {meta ? (
            <>
              <div className="card">
                <div className="kpi">
                  <div className="d"><b>{live.kmh}</b><small>km/h · cú đánh gần nhất</small></div>
                  <div className="d"><b>{setMaxKmh}</b><small>km/h · tối đa trong set</small></div>
                  <div><b>{f1(live.rt)}</b><small>giây · pha điểm hiện tại</small></div>
                  <div><b>{live.rallyHitsTotal}</b><small>lượt chạm · pha điểm hiện tại</small></div>
                </div>
              </div>
              <div className="card">
                <h3>Người chơi</h3>
                <table>
                  <thead>
                    <tr><th>Người</th><th>Vị trí</th><th>Chạm (pha / trận)</th><th>Quãng đường (m)</th><th>Chạy tối đa (km/h)</th></tr>
                  </thead>
                  <tbody>
                    {players.map((p, i) => {
                      const halfText = mode === 'double' ? (i < 2 ? 'Sân gần' : 'Sân xa') : (i === 0 ? 'Sân gần' : 'Sân xa')
                      return (
                        <tr key={i}>
                          <td><i className="dot" style={{ background: COL[i] }} />P{i + 1}</td>
                          <td>{halfText}</td>
                          <td className="big">{live.perPlayerRally[i] || 0}<small style={{ color: '#64748b' }}> / {live.perPlayerMatch[i] || 0}</small></td>
                          <td>{f1(p.dist)}</td>
                          <td>{f1(p.maxKmh)}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <div className="card">
                <h3>Vị trí trực tiếp và bản đồ nhiệt</h3>
                <div className="bar" style={{ margin: '0 0 8px' }}>
                  <select value={sel} onChange={e => setSel(e.target.value)}>
                    <option value="all">Tất cả người chơi</option>
                    {playerIndexes.map(i => <option key={i} value={i}>P{i + 1}</option>)}
                  </select>
                </div>
                <div className="maps">
                  <Mini meta={meta} frame={curFrame} rallies={rallies} t={t} />
                  <Heat meta={meta} framesRef={framesRef} heatStep={heatStep} sel={sel} />
                </div>
              </div>
              <div className="card">
                <h3>Các pha cầu đã hoàn tất</h3>
                {rallies.length ? rallies.map(r => (
                  <button key={r.n} className="row" onClick={() => go(r.start)}>
                    <span>Pha {r.n} · {r.dur}s · {r.hits} chạm · tối đa {r.maxKmh} km/h</span>
                    {r.landing && <span className={'tag ' + (r.landing.in ? 'in' : 'out')}>{r.landing.in ? 'In' : 'Out'}</span>}
                  </button>
                )) : <p>Đang theo dõi pha cầu đầu tiên...</p>}
              </div>
            </>
          ) : (
            <div className="card">
              <h3>Nhận diện vợt và đồng bộ quỹ đạo cầu</h3>
              <p>Hệ thống kết hợp mô hình nhận diện vợt và cầu với khung xương cổ tay để xác định chính xác thời điểm tiếp xúc vợt, đồng thời đồng bộ khung hình video nhằm giữ vòng định vị bám sát quả cầu theo thời gian thực.</p>
            </div>
          )}
        </div>
      </div>
    </>
  )
}