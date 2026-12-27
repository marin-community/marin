import { useEffect, useRef, useState } from 'react';
import { createJSONEditor, renderValue, SelectionType } from 'vanilla-jsoneditor';

function matchPath(record, value) {
  if (!value) return null;
  let location;
  try {
    location = JSON.parse(value);
  } catch {
    return null;
  }
  if (!Array.isArray(location) || !Number.isSafeInteger(location[0])) return null;
  const [conversationIndex, ...field] = location;
  const position = record.conversations.findIndex((conversation) => conversation.conversation_index === conversationIndex);
  if (position < 0) return null;
  const path = ['conversations', position, ...field];
  let target = record;
  for (const key of path) {
    if ((typeof key !== 'string' && !Number.isSafeInteger(key)) || target == null || !Object.hasOwn(target, key)) {
      return null;
    }
    target = target[key];
  }
  return typeof target === 'string' ? path : null;
}

export default function RolloutTree({ record, field }) {
  const target = useRef(null);
  const [focusError, setFocusError] = useState(false);
  useEffect(() => {
    const match = matchPath(record, field);
    const isAncestor = (path) => match && path.length <= match.length
      && path.every((key, index) => String(key) === String(match[index]));
    const isMatch = (path) => match && path.length === match.length && isAncestor(path);
    const editor = createJSONEditor({
      target: target.current,
      props: {
        content: { json: record },
        readOnly: true,
        mode: 'tree',
        ariaLabel: 'Stored rollout JSON',
        mainMenuBar: false,
        navigationBar: true,
        truncateTextSize: 180,
        onClassName: (path) => isMatch(path) ? 'hublot-json-match' : '',
        onRenderValue: (props) => renderValue(isMatch(props.path) ? { ...props, truncateTextSize: Infinity } : props),
      },
    });
    let mounted = true;
    editor.collapse([], true);
    editor.expand([], (path) => match ? isAncestor(path) : path.length <= 1);
    setFocusError(Boolean(field && !match));
    if (match) {
      editor.scrollTo(match).then(() => {
        if (!mounted) return;
        const element = editor.findElement(match);
        if (!element) {
          setFocusError(true);
          return;
        }
        editor.select({ type: SelectionType.value, path: match });
        element.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      }).catch(() => {
        if (mounted) setFocusError(true);
      });
    }
    return () => {
      mounted = false;
      void editor.destroy();
    };
  }, [record, field]);
  return <>
    {focusError && <p className="rollout-state" role="status">The matching field could not be opened.</p>}
    <div ref={target} className="rollout-json" />
  </>;
}
