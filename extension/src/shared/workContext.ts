import type { WorkContext } from './types';

export function collectWorkContext(): WorkContext {
  const clean = (value: string): string => {
    if (!value) return '';
    try {
      const url = new URL(value, location.href);
      if (!/^https?:$/.test(url.protocol) || url.username || url.password) return '';
      url.search = ''; url.hash = '';
      return url.href.replace(/\/$/, '');
    } catch { return ''; }
  };
  const url = clean(location.href);
  const canonical_url = clean(document.querySelector<HTMLLinkElement>('link[rel="canonical"]')?.href || location.href);
  // The server only learns that something was removed, never what.
  const partial_url = Boolean(location.search || location.hash.length > 1);
  let series_url = '';
  if (['comic-walker.com', 'www.comic-walker.com'].includes(location.hostname)) {
    const match = location.pathname.match(/^(\/detail\/[^/]+)(?:\/|$)/);
    if (match) series_url = location.origin + match[1];
  }
  // Read only an explicit parent-series reference; titles are display labels.
  for (const script of document.querySelectorAll('script[type="application/ld+json"]')) {
    try {
      const value = JSON.parse(script.textContent || '{}');
      const nodes = Array.isArray(value) ? value : value['@graph'] || [value];
      for (const node of nodes) {
        const parent = node.isPartOf;
        if (parent && ['ComicSeries', 'CreativeWorkSeries', 'BookSeries'].includes(parent['@type'])) {
          const candidate = clean(parent.url || parent['@id'] || '');
          if (candidate && new URL(candidate).hostname === location.hostname) series_url ||= candidate;
        }
      }
    } catch { /* Malformed metadata must not prevent translation. */ }
  }
  return { url, canonical_url, series_url, title: (document.querySelector<HTMLMetaElement>('meta[property="og:title"]')?.content || document.title).slice(0, 300), partial_url };
}
