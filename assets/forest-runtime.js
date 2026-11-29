'use strict'

// inputs: decompressed forest buffer. outputs: typed views of the trained trees.
function decodeForest(buffer) {
  const header = new DataView(buffer)
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4))
  if (magic !== 'MRF1') throw new Error('Unsupported forest format')
  const count = header.getUint32(4, true)
  const trees = header.getUint32(8, true)
  const features = header.getUint32(12, true)
  if (!count || !trees || features !== 5) throw new Error('Invalid forest dimensions')
  const wordOffset = Math.ceil((16 + trees * 4) / 8) * 8
  const valueOffset = Math.ceil((wordOffset + count * 4) / 8) * 8
  if (buffer.byteLength !== valueOffset + count * 8) throw new Error('Incomplete forest data')
  return {roots: new Uint32Array(buffer, 16, trees),
    words: new Uint32Array(buffer, wordOffset, count), values: new Float64Array(buffer, valueOffset, count)}
}

// inputs: decoded forest and five predictors. outputs: exact forest mean prediction.
function predictForest(forest, features) {
  const row = Float32Array.from(features)
  let total = 0
  for (const root of forest.roots) {
    let index = root
    let word = forest.words[index]
    let feature = word >>> 29
    while (feature !== 7) {
      index = row[feature] <= forest.values[index] ? index + 1 : word & 0x1fffffff
      word = forest.words[index]
      feature = word >>> 29
    }
    total += forest.values[index]
  }
  return total / forest.roots.length
}

globalThis.ForestRuntime = {decode: decodeForest, predict: predictForest}
