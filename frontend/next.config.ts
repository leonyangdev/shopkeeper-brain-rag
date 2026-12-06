import type { NextConfig } from "next";

/**
 * Next.js 配置。
 *
 * `output: "standalone"` 从阶段 4 就开始启用，目的是让阶段 8 的容器化
 * 直接复用同一套构建产物。开发模式不受影响。
 */
const nextConfig: NextConfig = {
  output: "standalone",
  reactStrictMode: true,
  // Next 16 会在 dev/build 时自动生成 AGENTS.md 与升级提示。本项目已有
  // 根目录的 AGENTS.md 作为唯一规则来源，关闭自动生成避免出现两份互相冲突的规则。
  agentRules: false,
  experimental: {
    agentUpgrade: false,
  },
};

export default nextConfig;