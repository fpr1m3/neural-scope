/**
 * Zero-copy binary WebSocket decoder for Neural Scope telemetry frames.
 *
 * Layout (little-endian):
 *   [0..4)  uint32  MAGIC ("NSCP" = 0x5043534E)
 *   [4..8)  uint32  headerLen
 *   [8..)   UTF-8 JSON header
 *   [...]   uint8[] neurons   [n_layers, n_neurons]
 *   [...]   uint8[] attention [n_layers, n_heads, attn_len]
 *   [...]   uint8[] router    [n_layers, n_experts] (optional, MoE models)
 */

const MAGIC = 0x5043534e;
const textDecoder = new TextDecoder("utf-8");

export function decodeBinaryFrame(buffer) {
  if (buffer.byteLength < 8) {
    throw new Error("Binary frame too short");
  }
  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  if (magic !== MAGIC) {
    throw new Error(`Unexpected frame magic: 0x${magic.toString(16)}`);
  }
  const headerLen = view.getUint32(4, true);
  const headerStart = 8;
  const headerEnd = headerStart + headerLen;
  const metaJson = textDecoder.decode(new Uint8Array(buffer, headerStart, headerLen));
  const meta = JSON.parse(metaJson);

  const neuronBytes = meta.neuron_bytes || 0;
  const attnBytes = meta.attn_bytes || 0;
  const routerBytes = meta.router_bytes || 0;
  const neurons = new Uint8Array(buffer, headerEnd, neuronBytes);
  const attention = new Uint8Array(buffer, headerEnd + neuronBytes, attnBytes);
  const router =
    routerBytes > 0
      ? new Uint8Array(buffer, headerEnd + neuronBytes + attnBytes, routerBytes)
      : null;

  return { meta, neurons, attention, router };
}
