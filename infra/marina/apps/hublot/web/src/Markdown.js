import { createElement, memo } from 'react';
import MarkdownIt from 'markdown-it';

// Trace text is untrusted. Escape raw HTML, allow only explicit web links
// and render image descriptions without ever creating an image element.
const markdown = new MarkdownIt({ html: false });
markdown.validateLink = (url) => /^https?:\/\//i.test(url);
markdown.renderer.rules.link_open = (tokens, index, options, _env, renderer) => {
  tokens[index].attrSet('rel', 'noreferrer');
  return renderer.renderToken(tokens, index, options);
};
markdown.renderer.rules.image = (tokens, index, options, env, renderer) => {
  const alt = renderer.renderInlineAsText(tokens[index].children, options, env);
  return markdown.utils.escapeHtml(alt || '[image]');
};

export default memo(function Markdown({ text }) {
  return createElement('div', {
    className: 'rollout-markdown', dangerouslySetInnerHTML: { __html: markdown.render(text) },
  });
});
