import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://frankorz.com',
  base: '/baryx',
  integrations: [starlight({
    title: 'Baryx',
    description: 'Deterministic 2D and 3D physics in Rust.',
    favicon: '/mark.svg',
    logo: { dark: './src/mark-dark.svg', light: './src/mark-light.svg', replacesTitle: false },
    social: [{ icon: 'github', label: 'GitHub', href: 'https://github.com/Latias94/baryx' }],
    customCss: ['./src/theme.css'],
    routeMiddleware: './src/starlightRouteData.ts',
    components: { ThemeProvider: './src/components/ThemeProvider.astro' },
    sidebar: [
      { label: 'Getting Started', items: [
        'getting-started/installation',
        'getting-started/quickstart-2d',
        'getting-started/quickstart-3d',
      ] },
      { label: 'Core Simulation', items: [
        'simulation/worlds-and-stepping',
        'simulation/rigid-bodies',
        'simulation/shapes-and-materials',
        'simulation/joints',
        'simulation/buoyancy-and-destruction',
        'simulation/scene-queries',
      ] },
      { label: 'Gameplay Extensions', items: [
        'extensions/character-virtual',
        'extensions/vehicle',
        'extensions/ragdoll',
        'extensions/softbody',
        'extensions/vhacd',
      ] },
      { label: 'Determinism & Rollback', items: [
        'determinism/cross-isa-determinism',
        'determinism/verim-math',
        'determinism/rollback-snapshots',
        'determinism/binary-persistence-and-netcode',
        'determinism/large-worlds',
      ] },
      { label: 'Engine Recipes', items: [
        'recipes/host-best-practices',
        'recipes/ecs-integration',
        'recipes/debug-draw',
        'recipes/troubleshooting',
      ] },
      { label: 'Benchmarks & Showcase', items: [
        'benchmarks/overview',
        'showcase/playground',
        'showcase/examples',
      ] },
      { label: 'API Reference', items: [
        { label: 'Baryx ↗', link: 'https://frankorz.com/baryx/api/baryx/' },
        { label: 'Verim ↗', link: 'https://frankorz.com/baryx/api/verim/' },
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
