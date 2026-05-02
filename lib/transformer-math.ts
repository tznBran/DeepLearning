export type Matrix = number[][];

export function matmul(A: Matrix, B: Matrix): Matrix {
  const m = A.length, k = A[0].length, n = B[0].length;
  const C: Matrix = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let p = 0; p < k; p++) s += A[i][p] * B[p][j];
      C[i][j] = s;
    }
  }
  return C;
}

export function transpose(A: Matrix): Matrix {
  const m = A.length, n = A[0].length;
  const T: Matrix = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < m; i++) for (let j = 0; j < n; j++) T[j][i] = A[i][j];
  return T;
}

export function scale(A: Matrix, s: number): Matrix {
  return A.map((row) => row.map((v) => v * s));
}

export function softmaxRows(A: Matrix): Matrix {
  return A.map((row) => {
    const max = Math.max(...row);
    const exps = row.map((v) => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((v) => v / sum);
  });
}

export function applyCausalMask(A: Matrix): Matrix {
  return A.map((row, i) => row.map((v, j) => (j > i ? -Infinity : v)));
}

export function scaledDotProductAttention(
  Q: Matrix,
  K: Matrix,
  V: Matrix,
  opts: { causal?: boolean } = {}
) {
  const dk = K[0].length;
  const scores = scale(matmul(Q, transpose(K)), 1 / Math.sqrt(dk));
  const masked = opts.causal ? applyCausalMask(scores) : scores;
  const weights = softmaxRows(masked);
  const output = matmul(weights, V);
  return { scores, masked, weights, output };
}

export function positionalEncoding(pos: number, dim: number, dModel: number) {
  const i = Math.floor(dim / 2);
  const denom = Math.pow(10000, (2 * i) / dModel);
  return dim % 2 === 0 ? Math.sin(pos / denom) : Math.cos(pos / denom);
}

export function peMatrix(seqLen: number, dModel: number): Matrix {
  const M: Matrix = [];
  for (let p = 0; p < seqLen; p++) {
    const row: number[] = [];
    for (let d = 0; d < dModel; d++) row.push(positionalEncoding(p, d, dModel));
    M.push(row);
  }
  return M;
}

export function round(x: number, n = 2) {
  const k = Math.pow(10, n);
  return Math.round(x * k) / k;
}
