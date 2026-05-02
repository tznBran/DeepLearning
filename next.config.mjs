/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // Transformers.js needs these aliases to avoid pulling in Node-only deps on the client.
  webpack: (config, { isServer }) => {
    config.resolve.alias = {
      ...config.resolve.alias,
      sharp$: false,
      "onnxruntime-node$": false,
    };
    return config;
  },
};
export default nextConfig;
