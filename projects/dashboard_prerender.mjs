// Build-time run of a dashboard's end-of-body script against a small stub DOM (no packages).
// stdin: JSON {html}. stdout: JSON {boxes: {id: {en, es, ratio}}, values: {name: {en, es}}}:
// boxes for every element with an id that is empty in the page, values for every [data-v=name] element.
import fs from 'fs';
import vm from 'vm';

const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'wbr']);
const TAG = /<(\/?)([a-zA-Z][\w-]*)((?:"[^"]*"|'[^']*'|[^>"'])*?)(\/?)>/g;
const ATTR = /([^\s=\/"']+)(?:="([^"]*)"|='([^']*)')?/g;
const esc = s => String(s).replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'}[c]));
const no = what => { throw new Error(`prerender: the stub DOM does not support ${what}`); };

// Any property that the stub does not define is an error, never silently ignored.
const strict = (target, name) => new Proxy(target, {
  get: (t, key) => key in t ? Reflect.get(t, key) : no(`${name}.${String(key)}`),
  set: (t, key, value) => key in t ? Reflect.set(t, key, value) : no(`setting ${name}.${String(key)}`)
});

function matches(node, part) {
  const m = /^([a-z]+)?(?:#([\w-]+))?(?:\.([\w-]+))?(?:\[([\w-]+)(?:="([^"]*)")?\])?$/i.exec(part) || no(`selector ${part}`);
  const [, tag, id, cls, attr, value] = m;
  return (!tag || node.tagName === tag) && (!id || node.attrs.get('id') === id) &&
    (!cls || (node.attrs.get('class') || '').split(/\s+/).includes(cls)) &&
    (!attr || (node.attrs.has(attr) && (value === undefined || node.attrs.get(attr) === value)));
}

const descendants = node => node.children.flatMap(c => [c, ...descendants(c)]);

function select(root, selector) {
  const parts = selector.trim().split(/\s+/);
  const last = parts.pop();
  return descendants(root).filter(node => {
    if (!matches(node, last)) return false;
    let up = node.parent;
    for (let i = parts.length - 1; i >= 0; i--, up = up.parent) {
      while (up && !matches(up, parts[i])) up = up.parent;
      if (!up) return false;
    }
    return true;
  });
}

function element(tagName, attrs = new Map()) {
  let onclick = null;
  const data = key => 'data-' + String(key).replace(/[A-Z]/g, c => '-' + c.toLowerCase());
  const node = {
    tagName, attrs, children: [], parent: null, raw: null, empty: false, style: {},
    dataset: new Proxy({}, {
      get: (_, key) => attrs.get(data(key)),
      set: (_, key, value) => { attrs.set(data(key), String(value)); return true; }
    }),
    classList: {
      toggle(name, on) {
        const set = new Set((attrs.get('class') || '').split(/\s+/).filter(Boolean));
        if (on ?? !set.has(name)) set.add(name); else set.delete(name);
        attrs.set('class', [...set].join(' '));
      }
    },
    setAttribute: (k, v) => { attrs.set(k, String(v)); },
    getAttribute: k => attrs.has(k) ? attrs.get(k) : null,
    removeAttribute: k => { attrs.delete(k); },
    addEventListener: () => {},
    appendChild(child) { child.remove(); child.parent = proxy; node.children.push(child); return child; },
    append(...items) { items.forEach(c => typeof c === 'string' ? no('append(text)') : node.appendChild(c)); },
    remove() {
      if (node.parent) node.parent.children.splice(node.parent.children.indexOf(proxy), 1);
      node.parent = null;
    },
    replaceChildren(...items) { node.children.length = 0; node.raw = null; node.append(...items); },
    querySelectorAll: s => select(proxy, s),
    set innerHTML(value) { node.children.length = 0; node.raw = String(value); parse(node.raw, proxy); },
    get innerHTML() { return inner(proxy); },
    set textContent(value) { node.children.length = 0; node.raw = esc(value); },
    set onclick(value) { onclick = value; },
    get onclick() { return onclick; },
    set href(value) { attrs.set('href', String(value)); },
    get href() { return attrs.get('href'); }
  };
  const proxy = strict(node, `<${tagName} id="${attrs.get('id') ?? ''}">`);
  return proxy;
}

function inner(node) {
  if (node.raw !== null) return node.raw;
  return node.children.map(c => {
    const attrs = [...c.attrs].map(([k, v]) => ` ${k}="${v.replace(/&/g, '&amp;').replace(/"/g, '&quot;')}"`).join('');
    return `<${c.tagName}${attrs}>${inner(c)}</${c.tagName}>`;
  }).join('');
}

// Tags and attributes only (no text nodes), enough for the selectors the scripts use.
function parse(html, root) {
  const stack = [root];
  let openEnd = -1;
  for (const m of html.matchAll(TAG)) {
    const [all, close, tag, rest, selfClosing] = m;
    const top = stack[stack.length - 1];
    if (close) {
      if (stack.length === 1 || top.tagName !== tag) no(`unbalanced </${tag}>`);
      if (m.index === openEnd) top.empty = true;
      stack.pop();
      continue;
    }
    const node = element(tag, new Map([...rest.matchAll(ATTR)].map(a => [a[1], a[2] ?? a[3] ?? ''])));
    node.parent = top;
    top.children.push(node);
    openEnd = -1;
    if (!selfClosing && !VOID.has(tag)) { stack.push(node); openEnd = m.index + all.length; }
  }
}

function run(html, script, lang) {
  const root = element('#document');
  const body = /<body[^>]*>([\s\S]*)<\/body>/.exec(html) || no('a page without <body>');
  parse(body[1].replace(/<!--[\s\S]*?-->|<(script|style)\b[\s\S]*?<\/\1>/g, ''), root);
  const template = descendants(root);
  const documentElement = strict({lang}, 'documentElement');
  const byId = id => template.find(n => n.attrs.get('id') === id) || no(`missing #${id}`);
  const document = strict({
    documentElement, title: '',
    getElementById: byId,
    querySelector: s => select(root, s)[0] || null,
    querySelectorAll: s => select(root, s),
    createElementNS: (_, tag) => element(tag)
  }, 'document');
  const page = 'https://prerender.invalid/';
  vm.runInNewContext(script, {
    document, URL,
    location: {href: page},
    history: {replaceState: () => {}},
    matchMedia: () => strict({addEventListener: () => {}}, 'matchMedia()'),
    // theme colors stay variables, so the prerendered legends follow light and dark
    getComputedStyle: () => ({getPropertyValue: name => `var(${name})`})
  });
  const values = new Map();
  for (const node of template.filter(n => n.attrs.has('data-v'))) {
    const name = node.attrs.get('data-v');
    if (!node.raw) no(`data-v="${name}" left unfilled by the script`);
    if (values.has(name) && values.get(name) !== node.raw) no(`data-v="${name}" with two different values`);
    values.set(name, node.raw);
  }
  const boxes = new Map(template.filter(n => n.empty && n.attrs.has('id') && n.attrs.get('id') !== 'tip')
    .map(n => [n.attrs.get('id'), n]));
  return {boxes, values};
}

function ratio(id, node) {
  const svgs = node.children.filter(c => c.tagName === 'svg');
  if (!svgs.length) return null;
  if (svgs.length !== 1 || node.children.length !== 1 || node.raw) no(`#${id} with an <svg> and other content`);
  const [, , w, h] = svgs[0].getAttribute('viewBox').split(/\s+/);
  return `${w} / ${h}`;
}

const {html} = JSON.parse(fs.readFileSync(0, 'utf8'));
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]).filter(s => s.includes('const D ='));
if (scripts.length !== 1) no(`${scripts.length} scripts with "const D =" (expected one)`);
const en = run(html, scripts[0], 'en'), es = run(html, scripts[0], 'es');
const boxes = {};
for (const [id, node] of en.boxes) {
  const a = ratio(id, node), b = ratio(id, es.boxes.get(id));
  if (!a !== !b) no(`#${id} being a chart in one language only`);
  boxes[id] = a ? {en: null, es: null, ratio: a === b ? a : {en: a, es: b}}
    : {en: inner(node), es: inner(es.boxes.get(id)), ratio: null};
}
const values = Object.fromEntries([...en.values].map(([name, text]) => [name, {en: text, es: es.values.get(name)}]));
process.stdout.write(JSON.stringify({boxes, values}));
