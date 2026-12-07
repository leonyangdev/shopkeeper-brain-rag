import { networkInterfaces } from "node:os";

import type { NextConfig } from "next";

/**
 * 开发模式允许经局域网访问的 host。
 *
 * Next 16 的 dev server 默认只信任 localhost：从 192.168.x.x 打开页面时，
 * HTML 能返回，但 `/_next/static/*` 会直接 403，浏览器拿不到 JS 就不会
 * 水合，页面会一直停在服务端渲染出来的「正在加载…」上。
 *
 * 这里直接枚举本机网卡地址，而不是把某个 IP 写死 —— 换个网络（家里 / 公司）
 * 地址就变了，枚举可以免去手改配置。IP 变化后重启 dev server 生效。
 * 需要额外来源时用 NEXT_ALLOWED_DEV_ORIGINS 覆盖（逗号分隔）。
 */
function devOrigins(): string[] {
  const configured = process.env.NEXT_ALLOWED_DEV_ORIGINS;
  if (configured) {
    return configured
      .split(",")
      .map((host) => host.trim())
      .filter(Boolean);
  }
  const hosts = new Set(["localhost", "127.0.0.1"]);
  for (const addresses of Object.values(networkInterfaces())) {
    for (const address of addresses ?? []) {
      if (address.family === "IPv4" && !address.internal) {
        hosts.add(address.address);
      }
    }
  }
  return [...hosts];
}

/**
 * Next.js 配置。
 *
 * `output: "standalone"` 从阶段 4 就开始启用，目的是让阶段 8 的容器化
 * 直接复用同一套构建产物。开发模式不受影响。
 */
const nextConfig: NextConfig = {
  output: "standalone",
  reactStrictMode: true,
  // 开发环境的 Next 指示器固定在左下角，会遮住侧边栏底部的 API 文档入口。
  // 关掉它让开发态与生产态保持一致，避免误判为 UI 被遮挡。
  devIndicators: false,
  // 局域网调试时（手机、另一台电脑）必须放行对应 host，否则静态资源 403。
  allowedDevOrigins: devOrigins(),
  // Next 16 会在 dev/build 时自动生成 AGENTS.md 与升级提示。本项目已有
  // 根目录的 AGENTS.md 作为唯一规则来源，关闭自动生成避免出现两份互相冲突的规则。
  agentRules: false,
  experimental: {
    agentUpgrade: false,
  },
};

export default nextConfig;