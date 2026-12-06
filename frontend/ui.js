export function node(tag, text, cls) {
  const result = document.createElement(tag);
  if (text !== undefined) result.textContent = text;
  if (cls) result.className = cls;
  return result;
}
export function icon(name, cls = "") {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("class", ("icon " + cls).trim());
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", new URL("./assets/icons.svg#" + name, import.meta.url).href);
  svg.append(use);
  return svg;
}
export function emptyState(symbol, title, body) {
  const wrap = node("div", undefined, "empty");
  const tile = node("span", undefined, "empty-icon");
  tile.append(icon(symbol));
  wrap.append(tile, node("strong", title), node("p", body));
  return wrap;
}
export const money = (value) =>
  new Intl.NumberFormat("en-IN", {
    style: "currency",
    currency: "INR",
    maximumFractionDigits: 0,
  }).format(value);
