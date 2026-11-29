'use strict'
importScripts('forest-runtime.js')

let source, codes, baseline, pairs
const forests = new Map(), scenarios = new Map()

// inputs: period. outputs: cached decoded browser forest.
async function loadForest(period) {
  if (!forests.has(period)) {
    forests.set(period, (async () => {
      postMessage({type: 'loading', period})
      const response = await fetch(source.models[period].url)
      if (!response.ok) throw new Error('Could not load prediction model')
      const stream = response.body.pipeThrough(new DecompressionStream('gzip'))
      const forest = ForestRuntime.decode(await new Response(stream).arrayBuffer())
      postMessage({type: 'loaded', period})
      return forest
    })())
  }
  try {
    return await forests.get(period)
  } catch (error) {
    forests.delete(period)
    throw error
  }
}

// inputs: scenario state values and period. outputs: updated directed counts.
async function updateScenario(message) {
  const forest = await loadForest(message.period)
  const started = performance.now()
  if (!scenarios.has(message.period)) {
    scenarios.set(message.period, {values: baseline.map(row => [...row]),
      counts: Float64Array.from(source.flows.map(row => row[message.period === 'pre' ? 2 : 3]))})
  }
  const scenario = scenarios.get(message.period)
  const changed = new Set()
  for (const [index, values] of message.values.entries()) {
    if (values[0] !== scenario.values[index][0] || values[1] !== scenario.values[index][1]) changed.add(index)
  }

  // recompute only routes involving an edited state
  for (const [index, pair] of pairs.entries()) {
    const [origin, destination, distance, border] = pair
    if (!changed.has(origin) && !changed.has(destination)) continue
    const from = message.values[origin], to = message.values[destination]
    scenario.counts[index] = ForestRuntime.predict(forest,
      [(from[0] - to[0]) / 100, from[1], to[1], distance, border])
  }
  scenario.values = message.values.map(row => [...row])
  const counts = scenario.counts.slice()
  postMessage({type: 'result', period: message.period, id: message.id, epoch: message.epoch,
    counts, milliseconds: performance.now() - started}, [counts.buffer])
}

// inputs: initialization or prediction request. outputs: model readiness and scenario results.
onmessage = async event => {
  const message = event.data
  try {
    if (message.type === 'init') {
      source = message.data
      codes = Object.keys(source.states)
      const index = new Map(codes.map((code, i) => [code, i]))
      baseline = codes.map(code => [source.states[code].rent, source.states[code].population])
      pairs = source.pairs.map(([origin, destination, distance, border]) =>
        [index.get(origin), index.get(destination), distance, border])
      postMessage({type: 'ready'})
    } else if (message.type === 'preload') await loadForest(message.period)
    else if (message.type === 'predict') await updateScenario(message)
  } catch (error) {
    postMessage({type: 'error', id: message.id, period: message.period, message: error.message})
  }
}
