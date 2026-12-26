/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// A minimal DOM the landing page's scripts can render into under Node. It
// implements the elements, selectors and layout boxes those scripts touch, so
// the render and column-resize checks assert on a real element tree instead of
// on source text.

class FakeEvent {
  constructor(type, init = {}) {
    this.type = type;
    this.bubbles = false;
    Object.assign(this, init);
  }
  preventDefault() {}
  stopPropagation() {}
}

class FakeNode {
  constructor(tag, namespace = null) {
    this.tagName = String(tag).toUpperCase();
    this.tag = String(tag);
    this.namespace = namespace;
    this.children = [];
    this.parentNode = null;
    this.style = {};
    this.dataset = {};
    this.attributes = new Map();
    this.listeners = new Map();
    this.className = '';
    this.textContent = '';
    this.value = '';
    this.title = '';
    this.hidden = false;
    this.tabIndex = null;
    this.id = '';
    this.width = 0;
    this.height = 0;
    this.clientWidth = 720;
    this.classList = {
      add: (...names) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        for (const name of names) set.add(name);
        this.className = [...set].join(' ');
      },
      remove: (...names) => {
        const set = new Set(this.className.split(/\s+/).filter(Boolean));
        for (const name of names) set.delete(name);
        this.className = [...set].join(' ');
      },
      contains: name => this.className.split(/\s+/).includes(name),
      toggle: (name, force) => {
        const has = this.classList.contains(name);
        const next = force === undefined ? !has : Boolean(force);
        if (next) this.classList.add(name); else this.classList.remove(name);
        return next;
      },
    };
  }

  get isConnected() {
    let node = this;
    while (node.parentNode) node = node.parentNode;
    return node.__connected === true;
  }

  append(...items) {
    for (const item of items) {
      if (typeof item === 'string') {
        this.textContent += item;
        continue;
      }
      item.parentNode = this;
      this.children.push(item);
    }
  }

  prepend(...items) {
    for (const item of [...items].reverse()) {
      if (typeof item === 'string') {
        this.textContent = item + this.textContent;
        continue;
      }
      item.parentNode = this;
      this.children.unshift(item);
    }
  }

  replaceChildren(...items) {
    this.children = [];
    this.textContent = '';
    this.append(...items);
  }

  insertBefore(item, reference) {
    item.parentNode = this;
    const index = this.children.indexOf(reference);
    if (index < 0) this.children.push(item);
    else this.children.splice(index, 0, item);
    return item;
  }

  remove() {
    if (!this.parentNode) return;
    const index = this.parentNode.children.indexOf(this);
    if (index >= 0) this.parentNode.children.splice(index, 1);
    this.parentNode = null;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === 'id') this.id = String(value);
    if (name === 'class') this.className = String(value);
  }

  getAttribute(name) {
    return this.attributes.get(name) ?? null;
  }

  removeAttribute(name) {
    this.attributes.delete(name);
    if (name === 'id') this.id = '';
    if (name === 'class') this.className = '';
  }

  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }

  removeEventListener(type, listener) {
    const entries = this.listeners.get(type) || [];
    const index = entries.indexOf(listener);
    if (index >= 0) entries.splice(index, 1);
  }

  dispatchEvent(event) {
    for (const listener of [...(this.listeners.get(event.type) || [])]) listener.call(this, event);
    return true;
  }

  /** Test helper: dispatch an event object literal to this node's listeners. */
  fire(type, init = {}) {
    const event = new FakeEvent(type, init);
    this.dispatchEvent(event);
    return event;
  }

  focus() {
    this.focused = true;
  }

  setPointerCapture(pointerId) {
    this.captured = pointerId;
  }

  hasPointerCapture(pointerId) {
    return this.captured === pointerId;
  }

  releasePointerCapture() {
    this.captured = null;
  }

  getBoundingClientRect() {
    if (this.measure) return this.measure();
    return {x: 0, y: 0, left: 0, top: 0, right: this.width, bottom: this.height, width: this.width, height: this.height};
  }

  scrollIntoView() {}
  showModal() {}
  close() {}

  childrenMatching(selector) {
    return this.children.filter(child => child.matches(selector));
  }

  matches(selector) {
    return String(selector).split(',').some(part => {
      const piece = part.trim();
      if (piece.startsWith('#')) return this.id === piece.slice(1);
      const match = /^([a-zA-Z][a-zA-Z0-9-]*)?((?:\.[\w-]+)*)$/.exec(piece);
      if (!match) return false;
      const [, tag, classes] = match;
      if (tag && this.tag !== tag.toLowerCase()) return false;
      return (classes.match(/\.[\w-]+/g) || []).every(name => this.classList.contains(name.slice(1)));
    });
  }

  querySelectorAll(selector) {
    const found = [];
    const walk = node => {
      for (const child of node.children) {
        if (child.matches(selector)) found.push(child);
        walk(child);
      }
    };
    walk(this);
    return found;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  querySelectorAllIncludingSelf(selector) {
    const found = this.matches(selector) ? [this] : [];
    return found.concat(this.querySelectorAll(selector));
  }
}

class FakeDocument {
  constructor() {
    this.byId = new Map();
    this.body = new FakeNode('body');
    this.body.__connected = true;
    this.documentElement = new FakeNode('html');
    this.readyState = 'complete';
    this.listeners = new Map();
  }

  createElement(tag) {
    const element = new FakeNode(tag);
    element.ownerDocument = this;
    return element;
  }

  createElementNS(namespace, tag) {
    const element = new FakeNode(tag, namespace);
    element.ownerDocument = this;
    return element;
  }

  getElementById(id) {
    return this.byId.get(id) ?? null;
  }

  register(id) {
    const element = this.body.querySelectorAll(`#${id}`)[0] ?? null;
    if (!element) throw new Error(`no element with id ${id}`);
    this.byId.set(id, element);
    return element;
  }

  querySelector(selector) {
    return this.body.querySelectorAll(selector)[0] ?? null;
  }

  querySelectorAll(selector) {
    return this.body.querySelectorAll(selector);
  }

  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }

  dispatchEvent(event) {
    for (const listener of [...(this.listeners.get(event.type) || [])]) listener(event);
    return true;
  }
}

/** Text sizes the scripts measure through a canvas: 7.6px per character. */
export const measureText = text => String(text || '').length * 7.6;

export function createDocument(ids) {
  const document = new FakeDocument();
  for (const id of ids) {
    const element = new FakeNode('div');
    element.id = id;
    document.body.append(element);
    document.byId.set(id, element);
  }
  return document;
}

/** Install the browser globals a landing-page script reads at load time. */
export function installGlobals({document, path = '/'} = {}) {
  const window = new EventTargetLike();
  const canvasPrototype = {
    getContext() {
      return {font: '', measureText: text => ({width: measureText(text)})};
    },
  };
  const localStorage = new LocalStorage();
  globalThis.window = window;
  globalThis.document = document;
  globalThis.location = {pathname: path};
  globalThis.localStorage = localStorage;
  globalThis.getComputedStyle = element => element.__computedStyle || {
    font: '12px system-ui',
    paddingLeft: '8px',
    paddingRight: '8px',
    whiteSpace: 'nowrap',
  };
  const createElement = document.createElement.bind(document);
  document.createElement = tag => {
    const element = createElement(tag);
    if (tag === 'canvas') Object.assign(element, canvasPrototype);
    return element;
  };
  globalThis.CustomEvent = class CustomEvent extends FakeEvent {
    constructor(type, init = {}) {
      super(type, init);
      this.detail = init.detail;
    }
  };
  return {window, document, localStorage};
}

class EventTargetLike {
  constructor() {
    this.listeners = new Map();
  }
  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }
  dispatchEvent(type) {
    for (const listener of this.listeners.get(type) || []) listener({type});
  }
}

class LocalStorage {
  constructor() {
    this.store = new Map();
  }
  getItem(key) {
    return this.store.has(key) ? this.store.get(key) : null;
  }
  setItem(key, value) {
    this.store.set(key, String(value));
  }
  removeItem(key) {
    this.store.delete(key);
  }
  clear() {
    this.store.clear();
  }
}

export {FakeNode};
