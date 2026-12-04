# 文档站容器。
#
# 为什么要单独一个镜像而不是在 compose 里写 command 跑 pnpm：
# compose 的 curl 类镜像没有 node，node 镜像又要先装依赖，而依赖安装需要
# 与宿主机一致的 pnpm 版本，这些只能落在镜像构建阶段。
# 固定到补丁版本：Node 大版本不影响 VitePress，但小版本升级会引入不同的
# Vite 依赖解析结果，锁死才能保证不同机器构建出的站点一致。
FROM node:24.13.0-bookworm-slim

# VitePress 的 lastUpdated 靠 `git log` 取每个页面的最后提交时间，
# 镜像里没有 git 就会报 `spawn git ENOENT` 并中断整站渲染。
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# 容器内 uid 与宿主机不同，git 会以「dubious ownership」拒绝读取仓库。
# 仓库是 bind mount 进来的宿主目录，属主天然对不上，这里直接放行。
RUN git config --global --add safe.directory '*'

# 工作目录对准挂载进来的仓库里 docs 这一层：
# VitePress 会在该目录执行 git，向上才能找到仓库根的 .git
WORKDIR /workspace/docs

# 必须锁到与宿主机相同的 pnpm 主版本。docs/pnpm-workspace.yaml 用的是
# pnpm 12 的 allowBuilds 配置，pnpm 9/10 不认识这个字段，会退回默认拦截
# 构建脚本，esbuild 的平台二进制装不上，vitepress dev 直接起不来。
RUN npm install -g pnpm@12.23.0

# 先只拷贝清单文件，让依赖层可缓存：改 markdown 不会触发重新 install。
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

EXPOSE 5173

# docs:dev 已带 --host 0.0.0.0，容器外可达
CMD ["pnpm", "run", "docs:dev"]