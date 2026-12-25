import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { getHeadings as hostIntegrationHeadings } from '../../docs/host-integration.md';
import { getHeadings as hostIntegrationZhHeadings } from '../../docs/host-integration.zh-CN.md';

const INCLUDED_HEADINGS: Record<string, () => Array<{ depth: number; slug: string; text: string }>> = {
  'recipes/host-best-practices': hostIntegrationHeadings,
  'zh-cn/recipes/host-best-practices': hostIntegrationZhHeadings,
};

export const onRequest = defineRouteMiddleware((context) => {
  const { id, toc } = context.locals.starlightRoute;
  const loader = INCLUDED_HEADINGS[id];
  if (!loader || !toc) return;
  for (const h of loader()) {
    if (h.depth === 2) {
      toc.items.push({ depth: h.depth, slug: h.slug, text: h.text, children: [] });
    } else if (h.depth === 3 && toc.items.length > 0) {
      toc.items[toc.items.length - 1].children.push({
        depth: h.depth,
        slug: h.slug,
        text: h.text,
        children: [],
      });
    }
  }
});
