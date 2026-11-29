'use strict'

const $ = id => document.getElementById(id)
const ns = 'http://www.w3.org/2000/svg'
const number = value => Math.round(value).toLocaleString('en-US')
const money = value => '$' + number(value)
const regions = [
  ['Northeast', '#470bf6', 'ME NH VT MA RI CT NY NJ PA'],
  ['Southeast', '#f81d78', 'DE MD DC VA WV KY TN NC SC GA FL AL MS AR LA'],
  ['Southwest', '#fd6c1d', 'OK TX NM AZ'],
  ['West', '#63ede0', 'CA NV UT CO WY ID MT OR WA AK HI'],
  ['Midwest', '#c3fc0d', 'ND SD NE KS MN IA MO WI IL IN MI OH']
]
const ui = {model: 'pre', selected: 'CA', threshold: 1000, adaptive: true, animate: true, predictor: 'rent', invertOrbit: false}
const defaultView = {yaw: -Math.PI / 10, tilt: Math.PI / 6}
const defaultCamera = {scale: .94, x: 685 * .06, y: 450 * .06, ...defaultView}
const camera = {...defaultCamera}
const boardCenter = {x: 462, y: 194, z: 120}
const radius = 56
const heightFactors = {}
const baselineStates = new Map()
let worker, workerReady = false, workerFailed = false, inFlight = null, pendingPrediction = null
let requestId = 0, scenarioEpoch = 0
const loadedModels = new Set()
const tiles = new Map(), models = new Map()
const groundGraphics = [], flowGraphics = []
let data, world, terrainLayer, labelLayer, flowLayer, definitions, flowColors, basis
let maxFlow = 1, viewFrame = 0, renderFrame = 0, drag = null, sceneOrder = ''
let suppressClickUntil = 0

// inputs: svg tag, attributes, parent. outputs: appended svg element.
function node(tag, attributes = {}, parent = world) {
  const element = document.createElementNS(ns, tag)
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value)
  parent.appendChild(element)
  return element
}

// inputs: region color and dark surface share. outputs: shaded region color.
function tint(hex, amount) {
  const rgb = hex.slice(1).match(/../g).map(value => parseInt(value, 16))
  const surface = [41, 50, 79]
  return `rgb(${rgb.map((value, index) => Math.round(value * (1 - amount) + surface[index] * amount)).join(',')})`
}

// inputs: polygon points, attributes, parent. outputs: svg polygon.
function polygon(points, attributes, parent) {
  return node('polygon', {points: points.map(point => point.join(',')).join(' '), ...attributes}, parent)
}

// inputs: selected state and keyboard focus flag. outputs: refreshed state view.
function pick(code, restoreFocus = false) {
  ui.selected = code
  render()
  if (restoreFocus && code) tiles.get(code).graphics.group.focus({preventScroll: true})
}

// inputs: tooltip text and pointer event. outputs: positioned tooltip.
function hint(text, event) {
  if (drag?.moved) return
  const box = $('landscape').getBoundingClientRect(), tip = $('tooltip')
  tip.textContent = text
  tip.hidden = false
  tip.style.left = `${Math.max(5, Math.min(box.width - 280, event.clientX - box.left + 15))}px`
  tip.style.top = `${Math.max(0, event.clientY - box.top - 75)}px`
}

// inputs: paired directed predictions. outputs: one net direction per state pair.
function netFlows(rows) {
  const directed = new Map(rows.map(row => [`${row.origin}:${row.destination}`, row]))
  const net = []
  for (const row of rows) {
    if (row.origin >= row.destination) continue
    const reverse = directed.get(`${row.destination}:${row.origin}`)
    if (!reverse || !Number.isFinite(row.count) || !Number.isFinite(reverse.count)) continue
    const difference = row.count - reverse.count
    if (!difference) continue
    net.push({origin: difference > 0 ? row.origin : row.destination,
      destination: difference > 0 ? row.destination : row.origin, count: Math.abs(difference)})
  }
  return net
}

// inputs: route. outputs: downhill, uphill, or equal-value category.
function flowKind(row) {
  const difference = data.states[row.origin][ui.predictor] - data.states[row.destination][ui.predictor]
  return difference > 0 ? 'down' : difference < 0 ? 'up' : 'flat'
}

// inputs: route. outputs: stream color matching the summary bar.
function flowColor(row) {
  return flowColors[flowKind(row)]
}

// inputs: camera position. outputs: world transform.
function applyCamera() {
  if (world) world.setAttribute('transform', `translate(${camera.x} ${camera.y}) scale(${camera.scale})`)
}

// inputs: zoom multiplier. outputs: clamped camera scale.
function zoom(factor) {
  const old = camera.scale
  camera.scale = Math.max(.5, Math.min(3, old * factor))
  camera.x = 685 - (685 - camera.x) * camera.scale / old
  camera.y = 450 - (450 - camera.y) * camera.scale / old
  applyCamera()
}

// inputs: camera angles. outputs: cached projection coefficients.
function refreshBasis() {
  basis = {c: Math.cos(camera.yaw), s: Math.sin(camera.yaw),
    lift: Math.cos(camera.tilt), height: Math.sin(camera.tilt)}
}

// inputs: world coordinates and column height. outputs: projected screen point.
function project(x, y, height = 0) {
  const dx = x - boardCenter.x, dy = y - boardCenter.y, dz = height - boardCenter.z
  return [685 + 1.16 * (basis.c * dx - basis.s * dy),
    450 + 1.16 * (basis.lift * (basis.s * dx + basis.c * dy) - basis.height * dz)]
}

// inputs: cubic curve points. outputs: projected svg path.
function pathFromPoints(points) {
  const projected = points.map(point => project(...point))
  return `M${projected[0]} C${projected[1]} ${projected[2]} ${projected[3]}`
}

// inputs: screen polygon. outputs: axis-aligned bounds.
function bounds(points) {
  return {left: Math.min(...points.map(point => point[0])), right: Math.max(...points.map(point => point[0])),
    top: Math.min(...points.map(point => point[1])), bottom: Math.max(...points.map(point => point[1]))}
}

// inputs: two rectangles. outputs: whether they overlap.
function overlaps(a, b) {
  return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top
}

// inputs: net route and current heights. outputs: center-to-center cubic curve points.
function curvePoints(row) {
  const origin = tiles.get(row.origin), destination = tiles.get(row.destination)
  const p = [origin.wx, origin.wy, origin.height], q = [destination.wx, destination.wy, destination.height]
  const dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2]
  const lift = Math.min(150, 25 + Math.hypot(dx, dy) * .14)
  return [p, [p[0] + dx / 3, p[1] + dy / 3, p[2] + dz / 3 + lift],
    [p[0] + dx * 2 / 3, p[1] + dy * 2 / 3, p[2] + dz * 2 / 3 + lift], q]
}

// inputs: current camera and scene. outputs: rotated columns, occluded labels, and streams.
function updateView() {
  if (!world) return
  const started = performance.now()
  refreshBasis()
  for (const {tile, element} of groundGraphics) {
    element.setAttribute('points', tile.corners.map(([x, y]) => project(x, y, -7).join(',')).join(' '))
  }
  const ordered = [...tiles.entries()].sort((a, b) =>
    (a[1].wx - b[1].wx) * basis.s + (a[1].wy - b[1].wy) * basis.c)
  const order = ordered.map(([code]) => code).join(':')
  if (order !== sceneOrder) {
    for (const [, tile] of ordered) {
      terrainLayer.appendChild(tile.graphics.group)
      labelLayer.appendChild(tile.graphics.labels)
    }
    sceneOrder = order
  }

  // project each exposed face and its label anchor
  for (const [, tile] of ordered) {
    const {top, codeLabel, priceLabel, faces, group} = tile.graphics
    const center = project(tile.wx, tile.wy, tile.height)
    const points = tile.corners.map(([x, y]) => project(x, y, tile.height))
    tile.screenPolygons = [{points, rectangle: bounds(points)}]
    tile.labelCenter = center
    tile.labelBounds = {left: center[0] - 48, right: center[0] + 48, top: center[1] - 40, bottom: center[1] + 25}
    top.setAttribute('points', points.map(point => point.join(',')).join(' '))
    codeLabel.setAttribute('x', center[0])
    codeLabel.setAttribute('y', center[1] - 8)
    priceLabel.setAttribute('x', center[0])
    priceLabel.setAttribute('y', center[1] + 15)
    group.setAttribute('data-center', center.join(','))
    group.setAttribute('data-height', tile.height)
    for (const face of faces) {
      const {a, b, panel, element, neighbor} = face
      const bottom = neighbor ? tiles.get(neighbor).height : 0
      const facing = ((a[0] + b[0]) / 2 - tile.wx) * basis.s + ((a[1] + b[1]) / 2 - tile.wy) * basis.c
      const visible = facing > 0 && bottom < tile.height
      panel.setAttribute('display', visible ? 'inline' : 'none')
      if (!visible) continue
      const wall = [project(...a, tile.height), project(...b, tile.height), project(...b, bottom), project(...a, bottom)]
      element.setAttribute('points', wall.map(point => point.join(',')).join(' '))
      tile.screenPolygons.push({points: wall, rectangle: bounds(wall)})
    }
  }

  // mask rear labels with the actual silhouettes of nearer columns
  for (const [index, [, tile]] of [...ordered.entries()].reverse()) {
    const {mask, white, occluders, labels} = tile.graphics
    const rectangle = tile.labelBounds
    const front = ordered.slice(index + 1).flatMap(([, other]) => other.screenPolygons)
      .filter(polygon => overlaps(rectangle, polygon.rectangle))
    for (const element of [mask, white]) {
      element.setAttribute('x', rectangle.left)
      element.setAttribute('y', rectangle.top)
      element.setAttribute('width', rectangle.right - rectangle.left)
      element.setAttribute('height', rectangle.bottom - rectangle.top)
    }
    occluders.replaceChildren()
    for (const polygon of front) node('polygon', {points: polygon.points.map(point => point.join(',')).join(' '), fill: '#000'}, occluders)
    labels.setAttribute('display', 'inline')
  }
  for (const graphic of flowGraphics) {
    const curve = pathFromPoints(curvePoints(graphic.row))
    for (const path of graphic.paths) path.setAttribute('d', curve)
    const color = flowColor(graphic.row)
    graphic.path.setAttribute('stroke', color)
    graphic.stream.setAttribute('fill', color)
  }
  applyCamera()
  $('landscape').setAttribute('data-projection-ms', (performance.now() - started).toFixed(2))
  $('landscape').setAttribute('data-yaw', camera.yaw)
  $('landscape').setAttribute('data-tilt', camera.tilt)
}

// inputs: pending camera changes. outputs: one projection update per frame.
function scheduleView() {
  if (viewFrame) return
  viewFrame = requestAnimationFrame(() => {
    viewFrame = 0
    updateView()
  })
}

// inputs: pending control changes. outputs: one chart update per frame.
function scheduleRender() {
  if (renderFrame) return
  renderFrame = requestAnimationFrame(() => {
    renderFrame = 0
    render()
  })
}

// inputs: two hexagon corners. outputs: shared edge identifier.
function edgeKey(a, b) {
  return [a, b].map(point => point.map(value => Math.round(value * 1000)).join(',')).sort().join(':')
}

// inputs: state tiles and predictor values. outputs: persistent columns and occlusion masks.
function drawTerrain() {
  groundGraphics.length = 0
  const ground = node('g', {'aria-hidden': 'true'})
  for (const tile of tiles.values()) {
    const element = polygon([], {fill: '#242f44', stroke: '#394a68', 'stroke-width': 1}, ground)
    groundGraphics.push({tile, element})
  }
  terrainLayer = node('g', {'aria-label': 'State hexagons'})
  labelLayer = node('g', {class: 'state-label-layer', 'aria-hidden': 'true'})
  for (const [code, tile] of tiles) {
    const info = data.states[code]
    const group = node('g', {class: 'terrain-state', tabindex: 0, role: 'button', 'data-state': code}, terrainLayer)
    const faces = []
    for (const side of [0, 1, 2, 3, 4, 5]) {
      const panel = node('g', {}, group)
      const element = polygon([], {fill: tint(tile.color, side === 0 ? .68 : .78),
        stroke: tint(tile.color, .82), class: 'plateau-side'}, panel)
      faces.push({a: tile.corners[side], b: tile.corners[(side + 1) % 6],
        neighbor: tile.neighbors[side], panel, element})
    }
    const top = polygon([], {class: 'plateau-top'}, group)
    const mask = node('mask', {id: `state-label-mask-${code}`, maskUnits: 'userSpaceOnUse',
      maskContentUnits: 'userSpaceOnUse', style: 'mask-type:luminance'}, definitions)
    const white = node('rect', {fill: '#fff'}, mask)
    const occluders = node('g', {}, mask)
    const labels = node('g', {mask: `url(#state-label-mask-${code})`}, labelLayer)
    const codeLabel = node('text', {class: 'plateau-label'}, labels)
    const priceLabel = node('text', {class: 'plateau-price'}, labels)
    codeLabel.textContent = code
    tile.graphics = {group, labels, top, codeLabel, priceLabel, faces, mask, white, occluders}
    group.onclick = () => pick(code)
    group.onkeydown = event => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault()
        pick(code, true)
      }
    }
    group.onpointermove = event => hint(`${info.name}\n${predictorName()}: ${formatValue(info[ui.predictor])}`, event)
    group.onpointerleave = () => { $('tooltip').hidden = true }
    node('title', {}, group).textContent = info.name
  }
  flowLayer = node('g', {'aria-label': 'Predicted net migration streams'})
  world.appendChild(labelLayer)
}

// inputs: visible net routes. outputs: center-to-center paths and moving dots.
function drawFlows(visible) {
  flowGraphics.length = 0
  flowLayer.replaceChildren()
  const layer = flowLayer
  const maximum = ui.adaptive ? Math.max(1, ...visible.map(row => row.count)) : maxFlow
  const cap = ui.adaptive ? (visible.length > 250 ? 4 : visible.length > 100 ? 7 : 12) : 16
  const dotLimit = Math.max(1, Math.min(12, Math.floor(800 / Math.max(1, visible.length))))
  for (const [index, row] of [...visible].sort((a, b) => b.count - a.count).entries()) {
    const points = curvePoints(row)
    const distance = Math.hypot(...points[3].map((value, i) => value - points[0][i]))
    const lift = 50
    const curve = pathFromPoints(points), color = flowColor(row)
    const width = Math.max(.9, Math.min(cap, row.count / maximum * cap))
    const ratio = Math.min(1, row.count / maximum)
    const id = `terrain-route-${index}`
    const path = node('path', {id, class: 'terrain-flow', d: curve, stroke: color,
      'stroke-width': width, 'stroke-opacity': .82,
      'data-origin': row.origin, 'data-destination': row.destination,
      'data-count': row.count, 'data-slope': flowKind(row)}, layer)
    const duration = Math.max(3, Math.min(15, (distance + lift) / 85))
    const dots = Math.max(1, Math.min(dotLimit, Math.ceil((3 + 10 * Math.sqrt(ratio)) * Math.min(1, distance / 350))))
    const stream = node('g', {class: 'flow-stream', fill: color, 'aria-hidden': 'true'}, layer)

    // animate dots along the net direction without arrowheads
    for (const dotIndex of Array.from({length: dots}, (_, i) => i)) {
      const dot = node('circle', {r: 1.8 + 1.9 * Math.sqrt(ratio),
        stroke: 'none', class: 'flow-dot'}, stream)
      const motion = node('animateMotion', {dur: `${duration}s`, begin: `${-duration * dotIndex / dots}s`,
        repeatCount: 'indefinite', calcMode: 'paced'}, dot)
      node('mpath', {href: `#${id}`}, motion)
    }
    const difference = data.states[row.destination][ui.predictor] - data.states[row.origin][ui.predictor]
    const kind = difference < 0 ? 'Downhill' : difference > 0 ? 'Uphill' : ui.predictor === 'rent' ? 'Same rent' : 'Same population'
    const description = `${data.states[row.origin].name} → ${data.states[row.destination].name}\n${number(row.count)} predicted net people\n${kind} · ${formatValue(Math.abs(difference))}${ui.predictor === 'rent' ? '/month' : ' people'}`
    const target = node('path', {d: curve, class: 'flow-target'}, layer)
    target.onpointermove = event => {
      if (drag?.moved) return
      path.classList.add('is-hovered')
      hint(description, event)
    }
    target.onpointerleave = () => {
      path.classList.remove('is-hovered')
      $('tooltip').hidden = true
    }
    target.onclick = event => {
      const state = document.elementsFromPoint(event.clientX, event.clientY)
        .map(element => element.closest('.terrain-state')).find(Boolean)
      if (state) pick(state.getAttribute('data-state'))
    }
    node('title', {}, target).textContent = description
    flowGraphics.push({row, paths: [path, target], path, stream})
  }
  world.appendChild(labelLayer)
}

// inputs: selected model, state, and threshold. outputs: net statistics and chart.
function updateStats() {
  const rows = models.get(ui.model)
  const relevant = rows.filter(row => !ui.selected || row.origin === ui.selected || row.destination === ui.selected)
  const visible = relevant.filter(row => row.count >= ui.threshold)
  const info = data.states[ui.selected]
  $('selectedState').textContent = info ? info.name : 'All states'
  $('rent').textContent = info ? money(info.rent) : '–'
  $('rentLabel').textContent = `${hasEdits() ? 'Scenario' : data.input_year} monthly rent`
  $('period').textContent = `${ui.model === 'pre' ? 'Pre-COVID' : 'Post-COVID'} model · ${data.input_year} inputs${hasEdits() ? ' · edited scenario' : ''}`
  const incoming = rows.filter(row => !ui.selected || row.destination === ui.selected).reduce((sum, row) => sum + row.count, 0)
  const outgoing = rows.filter(row => !ui.selected || row.origin === ui.selected).reduce((sum, row) => sum + row.count, 0)
  $('incoming').textContent = number(incoming)
  $('outgoing').textContent = number(outgoing)
  $('net').textContent = info ? `${incoming > outgoing ? '+' : ''}${number(incoming - outgoing)}` : '–'
  $('thresholdValue').textContent = number(ui.threshold)
  $('threshold').setAttribute('aria-valuetext', `${number(ui.threshold)} people`)
  $('visibleCount').textContent = `${number(visible.length)} predicted net flows shown`
  $('widthCaption').textContent = `${ui.adaptive ? 'Rescaled' : 'Fixed-scale'} widths · dots move to destination`
  $('landscape').setAttribute('data-model', ui.model)

  // summarize the flows currently shown on the chart
  const amounts = Object.fromEntries(['down', 'flat', 'up'].map(kind =>
    [kind, visible.filter(row => flowKind(row) === kind).reduce((sum, row) => sum + row.count, 0)]))
  const total = amounts.down + amounts.flat + amounts.up
  const percent = amount => total ? amount / total * 100 : 0
  $('downhillShare').textContent = `${percent(amounts.down).toFixed(1)}%`
  $('uphillShare').textContent = `${percent(amounts.up).toFixed(1)}%`
  $('downhillCount').textContent = `${number(amounts.down)} predicted net people`
  $('uphillCount').textContent = `${number(amounts.up)} predicted net people`
  const flatName = ui.predictor === 'rent' ? 'Same rent' : 'Same population'
  $('flatLabel').textContent = flatName
  $('flatShare').textContent = amounts.flat ? `${flatName} ${percent(amounts.flat).toFixed(1)}% · ${number(amounts.flat)}` : ''
  $('flatKey').hidden = !amounts.flat
  for (const [kind, id] of [['down', 'downhillBar'], ['flat', 'flatBar'], ['up', 'uphillBar']]) {
    $(id).style.width = `${percent(amounts[kind])}%`
  }
  for (const button of document.querySelectorAll('button[data-model]')) {
    button.setAttribute('aria-pressed', String(button.dataset.model === ui.model))
  }

  // list the largest net connections without adding another state selector
  $('connections').replaceChildren()
  const ranked = [...relevant].sort((a, b) => b.count - a.count).slice(0, 5)
  for (const row of ranked) {
    const item = document.createElement('div')
    item.className = 'connection'
    item.innerHTML = `<div class="connection-line"><span>${row.origin} → ${row.destination}</span><span>${number(row.count)}</span></div><div class="bar"><i></i></div>`
    item.querySelector('i').style.width = `${row.count / ranked[0].count * 100}%`
    item.querySelector('i').style.background = flowColor(row)
    $('connections').appendChild(item)
  }
  updateEditor()
  return visible
}

// inputs: current scene and model counts. outputs: refreshed columns, streams, and statistics.
function render() {
  refreshBasis()
  const visible = updateStats()
  const svg = $('landscape')
  svg.setAttribute('aria-label', `${predictorName()} landscape with predicted net migration streams`)
  if (!world) {
    svg.replaceChildren()
    definitions = node('defs', {}, svg)
    world = node('g', {id: 'terrain-world'}, svg)
    drawTerrain()
  }
  for (const [code, tile] of tiles) {
    const active = ui.selected === code
    tile.graphics.group.setAttribute('class', `terrain-state${active ? ' is-selected' : ''}`)
    tile.graphics.group.setAttribute('aria-pressed', String(active))
    tile.graphics.group.setAttribute('aria-label', `${data.states[code].name}, ${formatValue(data.states[code][ui.predictor])}`)
    tile.graphics.top.setAttribute('fill', tint(tile.color, active ? .42 : .50))
    tile.graphics.priceLabel.textContent = formatValue(data.states[code][ui.predictor], true)
  }
  drawFlows(visible)
  updateView()
  updateMotion()
}

// inputs: active height variable. outputs: readable predictor name.
function predictorName() {
  return ui.predictor === 'rent' ? 'Monthly rent' : 'Population'
}

// inputs: predictor value and compact flag. outputs: formatted value.
function formatValue(value, compact = false) {
  if (ui.predictor === 'rent') return money(value)
  return compact ? new Intl.NumberFormat('en-US', {notation: 'compact', maximumFractionDigits: 1}).format(value) : number(value)
}

// inputs: scenario states and fixed height scales. outputs: updated column heights.
function updateHeights() {
  for (const [code, tile] of tiles) {
    tile.height = data.states[code][ui.predictor] * heightFactors[ui.predictor]
    if (tile.graphics) tile.graphics.priceLabel.textContent = formatValue(data.states[code][ui.predictor], true)
  }
  $('heightKey').textContent = `Height = ${predictorName().toLowerCase()}`
}

// inputs: current state values. outputs: whether any scenario input is edited.
function hasEdits() {
  return [...baselineStates].some(([code, baseline]) =>
    data.states[code].rent !== baseline.rent || data.states[code].population !== baseline.population)
}

// inputs: current selection and inference state. outputs: scenario controls and status.
function updateEditor() {
  const info = data.states[ui.selected]
  const field = $('predictorValue')
  field.disabled = !info || workerFailed
  field.min = ui.predictor === 'rent' ? 100 : 10000
  field.max = ui.predictor === 'rent' ? 6000 : 120000000
  if (document.activeElement !== field || drag?.mode === 'edit' || field.dataset.state !== ui.selected) {
    field.value = info ? Math.round(info[ui.predictor]) : ''
    field.dataset.state = ui.selected
  }
  $('predictorValueLabel').textContent = `${info ? info.name : 'Selected state'} ${predictorName().toLowerCase()}`
  $('resetState').disabled = !info
  $('resetScenario').disabled = !hasEdits()
  const status = $('predictionStatus')
  status.classList.toggle('is-error', workerFailed)
  status.textContent = workerFailed ? 'Prediction updates unavailable' :
    !loadedModels.has(ui.model) ? 'Loading prediction model…' :
    inFlight || pendingPrediction ? 'Updating predictions…' : hasEdits() ? 'Edited scenario' : `${data.input_year} baseline`
  document.querySelector('.statistics').setAttribute('aria-busy', String(Boolean(inFlight || pendingPrediction)))
}

// inputs: latest scenario values. outputs: queued worker prediction request.
function requestPrediction() {
  if (workerFailed) return
  pendingPrediction = {type: 'predict', period: ui.model, id: ++requestId, epoch: scenarioEpoch,
    values: Object.values(data.states).map(info => [info.rent, info.population])}
  sendPrediction()
  updateEditor()
}

// inputs: pending request and worker availability. outputs: one active inference request.
function sendPrediction() {
  if (!workerReady || inFlight || !pendingPrediction) return
  inFlight = pendingPrediction
  pendingPrediction = null
  worker.postMessage(inFlight)
}

// inputs: state, predictor, and value. outputs: immediate height edit and updated predictions.
function setStateValue(code, predictor, value) {
  if (workerFailed || !Number.isFinite(value)) return
  const limits = predictor === 'rent' ? [100, 6000] : [10000, 120000000]
  const updated = Math.max(limits[0], Math.min(limits[1], Math.round(value)))
  if (data.states[code][predictor] === updated) return
  data.states[code][predictor] = updated
  updateHeights()
  updateStats()
  scheduleView()
  requestPrediction()
}

// inputs: saved model metadata and base predictions. outputs: background inference worker.
function startPredictions() {
  for (const model of Object.values(data.models)) {
    model.url = new URL(`data/processed/visualization/${model.browser_forest.file}`, document.baseURI).href
  }
  worker = new Worker('assets/prediction-worker.js')
  worker.onmessage = event => {
    const message = event.data
    if (message.type === 'ready') {
      workerReady = true
      worker.postMessage({type: 'preload', period: ui.model})
      sendPrediction()
    } else if (message.type === 'loaded') loadedModels.add(message.period)
    else if (message.type === 'result') {
      if (inFlight?.id === message.id) inFlight = null
      if (message.epoch === scenarioEpoch) {
        const rows = data.flows.map((row, index) => ({origin: row[0], destination: row[1], count: message.counts[index]}))
        models.set(message.period, netFlows(rows))
        maxFlow = Math.max(1, ...[...models.values()].flatMap(rows => rows.map(row => row.count)))
        $('landscape').setAttribute('data-inference-ms', message.milliseconds.toFixed(2))
        if (message.period === ui.model) render()
      }
      sendPrediction()
    } else if (message.type === 'error') {
      if (inFlight?.id === message.id) inFlight = null
      pendingPrediction = null
      workerFailed = true
      console.error(message.message)
    }
    updateEditor()
  }
  worker.onerror = () => {
    workerFailed = true
    inFlight = null
    pendingPrediction = null
    updateEditor()
  }
  worker.postMessage({type: 'init', data})
}

// inputs: predictor controls and reset actions. outputs: synchronized scenario edits.
function bindScenarioControls() {
  $('predictor').onchange = event => {
    ui.predictor = event.target.value
    updateHeights()
    render()
  }
  $('predictorValue').onchange = event => {
    if (ui.selected && event.target.value !== '') setStateValue(ui.selected, ui.predictor, Number(event.target.value))
    event.target.value = ui.selected ? Math.round(data.states[ui.selected][ui.predictor]) : ''
  }
  $('resetState').onclick = () => {
    if (!ui.selected) return
    const baseline = baselineStates.get(ui.selected)
    data.states[ui.selected].rent = baseline.rent
    data.states[ui.selected].population = baseline.population
    updateHeights()
    render()
    requestPrediction()
  }
  $('resetHeights').onclick = () => $('resetScenario').onclick()
  $('resetScenario').onclick = () => {
    scenarioEpoch += 1
    for (const [code, baseline] of baselineStates) {
      data.states[code].rent = baseline.rent
      data.states[code].population = baseline.population
    }
    for (const [period, index] of [['pre', 2], ['post', 3]]) {
      models.set(period, netFlows(data.flows.map(row => ({origin: row[0], destination: row[1], count: row[index]}))))
    }
    updateHeights()
    render()
    requestPrediction()
  }
}

// inputs: animation preference. outputs: playing or paused streams.
function updateMotion() {
  const svg = $('landscape')
  if (ui.animate) svg.unpauseAnimations()
  else svg.pauseAnimations()
  $('motionToggle').textContent = ui.animate ? 'Pause' : 'Play'
  $('motionToggle').setAttribute('aria-label', ui.animate ? 'Pause flow animation' : 'Play flow animation')
  $('motionToggle').setAttribute('aria-pressed', String(ui.animate))
}

// inputs: pointer, keyboard, and wheel events. outputs: camera rotation, pan, and zoom.
function bindCamera() {
  const svg = $('landscape'), pointers = new Map()
  let pinch = null
  const localPoint = (x, y) => new DOMPoint(x, y).matrixTransform(svg.getScreenCTM().inverse())
  svg.addEventListener('selectstart', event => event.preventDefault())
  svg.addEventListener('dragstart', event => event.preventDefault())
  svg.addEventListener('contextmenu', event => { if (event.ctrlKey || drag?.mode === 'edit') event.preventDefault() })
  svg.addEventListener('click', event => {
    if (performance.now() < suppressClickUntil) {
      event.preventDefault()
      event.stopImmediatePropagation()
    }
  }, true)
  svg.addEventListener('wheel', event => {
    event.preventDefault()
    zoom(event.deltaY < 0 ? 1.08 : 1 / 1.08)
  }, {passive: false})
  svg.onkeydown = event => {
    if (event.target !== svg || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) return
    event.preventDefault()
    const direction = ui.invertOrbit ? -1 : 1
    if (event.key === 'ArrowLeft') camera.yaw += .12 * direction
    if (event.key === 'ArrowRight') camera.yaw -= .12 * direction
    if (event.key === 'ArrowUp') camera.tilt = Math.max(.04, Math.min(1.45, camera.tilt + .08 * direction))
    if (event.key === 'ArrowDown') camera.tilt = Math.max(.04, Math.min(1.45, camera.tilt - .08 * direction))
    scheduleView()
  }
  svg.onpointerdown = event => {
    if (event.button !== 0 && event.button !== 1) return
    event.preventDefault()
    document.activeElement?.blur?.()
    window.getSelection()?.removeAllRanges()
    pointers.set(event.pointerId, {x: event.clientX, y: event.clientY})
    if (pointers.size === 1) {
      const state = document.elementsFromPoint(event.clientX, event.clientY)
        .map(element => element.closest('.terrain-state')).find(Boolean)
      if (event.ctrlKey && state && !workerFailed) {
        const code = state.getAttribute('data-state')
        ui.selected = code
        drag = {id: event.pointerId, x: event.clientX, y: event.clientY, mode: 'edit', code,
          predictor: ui.predictor, value: data.states[code][ui.predictor], moved: false}
        svg.setPointerCapture(event.pointerId)
        document.querySelector('.terrain-wrap').classList.add('is-editing')
        render()
        return
      }
      drag = {id: event.pointerId, x: event.clientX, y: event.clientY, startX: camera.x, startY: camera.y,
        yaw: camera.yaw, tilt: camera.tilt, pan: event.shiftKey || event.button === 1, moved: false,
        clickedCode: state?.getAttribute('data-state')}
    } else if (pointers.size === 2) {
      const [a, b] = [...pointers.values()]
      const middle = localPoint((a.x + b.x) / 2, (a.y + b.y) / 2)
      pinch = {distance: Math.hypot(a.x - b.x, a.y - b.y), middle, scale: camera.scale, x: camera.x, y: camera.y}
      drag = null
      for (const id of pointers.keys()) svg.setPointerCapture(id)
      suppressClickUntil = performance.now() + 500
    }
  }
  svg.onpointermove = event => {
    if (!pointers.has(event.pointerId)) return
    pointers.set(event.pointerId, {x: event.clientX, y: event.clientY})
    if (pinch && pointers.size === 2) {
      const [a, b] = [...pointers.values()], middle = localPoint((a.x + b.x) / 2, (a.y + b.y) / 2)
      camera.scale = Math.max(.5, Math.min(3, pinch.scale * Math.hypot(a.x - b.x, a.y - b.y) / Math.max(1, pinch.distance)))
      const ratio = camera.scale / pinch.scale
      camera.x = middle.x - (pinch.middle.x - pinch.x) * ratio
      camera.y = middle.y - (pinch.middle.y - pinch.y) * ratio
      applyCamera()
      return
    }
    if (!drag) return
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y
    if (drag.mode === 'edit') {
      if (!drag.moved && Math.abs(dy) < 3) return
      drag.moved = true
      const pixelsPerUnit = 1.16 * Math.sin(camera.tilt) * heightFactors[drag.predictor] * camera.scale * svg.getBoundingClientRect().width / 1370
      const step = drag.predictor === 'rent' ? 1 : 10000
      const value = Math.round((drag.value - dy / Math.max(1e-8, pixelsPerUnit)) / step) * step
      setStateValue(drag.code, drag.predictor, value)
      return
    }
    if (!drag.moved && Math.hypot(dx, dy) < 4) return
    drag.moved = true
    svg.setPointerCapture(event.pointerId)
    $('tooltip').hidden = true
    if (drag.pan) {
      const factor = 1370 / svg.getBoundingClientRect().width
      camera.x = drag.startX + dx * factor
      camera.y = drag.startY + dy * factor
      applyCamera()
    } else {
      const direction = ui.invertOrbit ? -1 : 1
      camera.yaw = drag.yaw - dx * .006 * direction
      camera.tilt = Math.max(.04, Math.min(1.45, drag.tilt - dy * .004 * direction))
      scheduleView()
    }
  }
  const finishPointer = event => {
    const clickedCode = event.type !== 'pointercancel' && !drag?.moved && !pinch && drag?.mode !== 'edit' ? drag?.clickedCode : null
    if (clickedCode) {
      suppressClickUntil = performance.now() + 200
      pick(clickedCode)
    }
    if (drag?.moved || pinch) suppressClickUntil = performance.now() + 200
    pointers.delete(event.pointerId)
    document.querySelector('.terrain-wrap').classList.remove('is-editing')
    pinch = null
    if (pointers.size === 1) {
      const [id, point] = [...pointers.entries()][0]
      drag = {id, ...point, startX: camera.x, startY: camera.y, yaw: camera.yaw, tilt: camera.tilt, pan: false, moved: true}
    } else drag = null
  }
  svg.onpointerup = svg.onpointercancel = finishPointer
}

// inputs: static scenario json. outputs: interactive migration landscape.
async function init() {
  const response = await fetch('data/processed/visualization/migration_predictions.json')
  if (!response.ok) throw new Error('Could not load model predictions')
  data = await response.json()
  for (const [code, info] of Object.entries(data.states)) baselineStates.set(code, {...info})
  heightFactors.rent = 380 / Math.max(...Object.values(data.states).map(info => info.rent))
  heightFactors.population = 380 / Math.max(...Object.values(data.states).map(info => info.population))
  const styles = getComputedStyle(document.body)
  flowColors = Object.fromEntries(['down', 'up', 'flat'].map(kind =>
    [kind, styles.getPropertyValue(`--flow-${kind}`).trim()]))

  // build shared state columns for both sets of predictions
  for (const [code, info] of Object.entries(data.states)) {
    const [q, r] = info.position
    const region = regions.find(record => record[2].split(' ').includes(code))
    if (!region) throw new Error(`Missing region: ${code}`)
    const wx = radius * 1.5 * q, wy = radius * Math.sqrt(3) * (r + q % 2 / 2)
    const height = info[ui.predictor] * heightFactors[ui.predictor]
    const corners = Array.from({length: 6}, (_, i) =>
      [wx + radius * Math.cos(i * Math.PI / 3), wy + radius * Math.sin(i * Math.PI / 3)])
    tiles.set(code, {q, r, wx, wy, height, corners, color: region[1], neighbors: Array(6).fill(null)})
  }
  if (tiles.size !== 51) throw new Error('The landscape must include all states and dc')
  const edges = new Map()
  for (const [code, tile] of tiles) {
    for (const side of [0, 1, 2, 3, 4, 5]) {
      const key = edgeKey(tile.corners[side], tile.corners[(side + 1) % 6])
      if (edges.has(key)) {
        const other = edges.get(key)
        tile.neighbors[side] = other.code
        tiles.get(other.code).neighbors[other.side] = code
      } else edges.set(key, {code, side})
    }
  }
  for (const [period, index] of [['pre', 2], ['post', 3]]) {
    const rows = netFlows(data.flows.map(row => ({origin: row[0], destination: row[1], count: row[index]})))
    models.set(period, rows)
    for (const row of rows) maxFlow = Math.max(maxFlow, row.count)
  }
  $('legend').innerHTML = regions.map(([name, color]) => `<span><i style="background:${tint(color, .50)}"></i>${name}</span>`).join('')
  $('heightKey').textContent = `Height = ${predictorName().toLowerCase()}`
  $('adaptiveScale').checked = ui.adaptive
  $('threshold').value = 200
  $('reset').onclick = () => pick('')
  $('threshold').oninput = event => {
    ui.threshold = Math.round(25000 * (+event.target.value / 1000) ** 2)
    $('thresholdValue').textContent = number(ui.threshold)
    scheduleRender()
  }
  $('adaptiveScale').onchange = event => {
    ui.adaptive = event.target.checked
    scheduleRender()
  }
  for (const button of document.querySelectorAll('button[data-model]')) {
    button.onclick = () => {
      ui.model = button.dataset.model
      render()
      requestPrediction()
    }
  }
  $('motionToggle').onclick = () => {
    ui.animate = !ui.animate
    updateMotion()
  }
  $('invertOrbit').checked = ui.invertOrbit
  $('invertOrbit').onchange = event => { ui.invertOrbit = event.target.checked }
  $('zoomIn').onclick = () => zoom(1.2)
  $('zoomOut').onclick = () => zoom(1 / 1.2)
  $('zoomReset').onclick = () => {
    Object.assign(camera, defaultCamera)
    scheduleView()
  }
  bindScenarioControls()
  bindCamera()
  render()
  startPredictions()
}

init().catch(error => {
  $('error').hidden = false
  $('error').textContent = `Could not load migration predictions. ${error.message}`
  console.error(error)
})
