import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://frankorz.com',
  base: '/baryx',
  integrations: [starlight({
    title: 'Baryx',
    description: 'Deterministic 2D and 3D physics in Rust.',
    defaultLocale: 'root',
    locales: {
      root: { label: 'English', lang: 'en' },
      'zh-cn': { label: '简体中文', lang: 'zh-CN' },
    },
    favicon: '/mark.svg',
    logo: { dark: './src/mark-dark.svg', light: './src/mark-light.svg', replacesTitle: false },
    social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/Latias94/baryx' }],
    customCss: ['./src/theme.css'],
    routeMiddleware: './src/starlightRouteData.ts',
    components: { ThemeProvider: './src/components/ThemeProvider.astro' },
    sidebar: [
      { label: 'Getting Started', translations: { 'zh-CN': '快速开始' }, items: [
        'getting-started/installation',
        'getting-started/quickstart-2d',
        'getting-started/quickstart-3d',
      ] },
      { label: 'Core Simulation', translations: { 'zh-CN': '核心模拟' }, items: [
        'simulation/worlds-and-stepping',
        'simulation/rigid-bodies',
        'simulation/shapes-and-materials',
        'simulation/joints',
        'simulation/buoyancy-and-destruction',
        'simulation/scene-queries',
      ] },
      { label: 'Gameplay Extensions', translations: { 'zh-CN': '玩法扩展' }, items: [
        'extensions/character-virtual',
        'extensions/vehicle',
        'extensions/ragdoll',
        'extensions/softbody',
        'extensions/vhacd',
      ] },
      { label: 'Determinism & Rollback', translations: { 'zh-CN': '确定性与回滚' }, items: [
        'determinism/cross-isa-determinism',
        'determinism/verim-math',
        'determinism/rollback-snapshots',
        'determinism/binary-persistence-and-netcode',
        'determinism/large-worlds',
      ] },
      { label: 'Engine Recipes', translations: { 'zh-CN': '引擎实战指南' }, items: [
        'recipes/host-best-practices',
        'recipes/ecs-integration',
        'recipes/debug-draw',
        'recipes/troubleshooting',
      ] },
      { label: 'Benchmarks & Showcase', translations: { 'zh-CN': '性能基准与演示' }, items: [
        'benchmarks/overview',
        'showcase/playground',
        'showcase/replayer',
        'showcase/examples',
        'showcase/ecosystem',
      ] },
      { label: 'API Reference', translations: { 'zh-CN': 'API 参考' }, items: [
        { label: 'Baryx ↗', translations: { 'zh-CN': 'Baryx 文档 ↗' }, link: 'https://frankorz.com/baryx/api/baryx/' },
        { label: 'Verim ↗', translations: { 'zh-CN': 'Verim 文档 ↗' }, link: 'https://frankorz.com/baryx/api/verim/' },
      ] },
    ],
  })],
  vite: {
    server: {
      fs: {
        allow: ['..'],
      },
    },
  },
});
