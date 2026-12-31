// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0
//
// Score a Three.js answer by rendering it in the environment that exists for the scene: headless
// Chromium with the three.js module the image ships. The answer is one HTML file; its CDN import of
// three.js is rewritten to the local module, so a page that renders here renders without the network.
// A scene counts when the page raises no error, has a canvas, and paints more than a blank frame: a
// solid 640x480 page compresses to about 1.5 KB, while a lit scene with geometry does not.

const fs = require("fs");
const os = require("os");
const path = require("path");

const puppeteer = require("/opt/scene/node_modules/puppeteer-core");

const CHROMIUM = "/usr/bin/chromium";
const THREE_MODULE = "file:///opt/scene/node_modules/three/build/three.module.js";
const CDN_IMPORT = /https?:\/\/cdnjs\.cloudflare\.com\/ajax\/libs\/three\.js\/[^"'` )]+/g;
const DEFAULT_MIN_BYTES = 3000;
const VIEWPORT = { width: 640, height: 480 };

function report(detail, reward) {
  console.log(JSON.stringify(detail));
  console.log(reward.toFixed(4));
}

async function score(html, config) {
  if (!html.trim()) {
    return [{ reason: "no_html" }, 0.0];
  }
  if (!/<canvas|WebGLRenderer|THREE\./i.test(html)) {
    return [{ reason: "no_scene" }, 0.0];
  }
  const staged = html.replace(CDN_IMPORT, THREE_MODULE);
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "threejs-grade-"));
  const page_path = path.join(directory, "scene.html");
  fs.writeFileSync(page_path, staged);
  const errors = [];
  const browser = await puppeteer.launch({
    executablePath: CHROMIUM,
    headless: "new",
    args: [
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--allow-file-access-from-files",
      "--use-gl=swiftshader",
      "--enable-unsafe-swiftshader",
    ],
  });
  try {
    const page = await browser.newPage();
    page.on("pageerror", (error) => errors.push(String(error).slice(0, 300)));
    await page.setViewport(VIEWPORT);
    await page.goto("file://" + page_path, { waitUntil: "load", timeout: 60000 });
    await new Promise((resolve) => setTimeout(resolve, 2000));
    const scene = await page.evaluate(() => {
      const canvas = document.querySelector("canvas");
      return { canvas: Boolean(canvas), width: canvas ? canvas.width : 0, height: canvas ? canvas.height : 0 };
    });
    const shot = await page.screenshot({ type: "png" });
    const detail = {
      canvas: scene.canvas,
      width: scene.width,
      height: scene.height,
      screenshot_bytes: shot.length,
      errors: errors.slice(0, 3),
    };
    if (errors.length > 0) {
      return [{ ...detail, reason: "page_error" }, 0.0];
    }
    if (!scene.canvas) {
      return [{ ...detail, reason: "no_canvas" }, 0.0];
    }
    const minimum = Number(config.min_screenshot_bytes || DEFAULT_MIN_BYTES);
    const painted = shot.length >= minimum;
    return [{ ...detail, reason: painted ? "rendered" : "blank_frame", min_bytes: minimum }, painted ? 1.0 : 0.0];
  } finally {
    await browser.close();
    fs.rmSync(directory, { recursive: true, force: true });
  }
}

async function main() {
  const config = JSON.parse(process.env.VERIFY_TASK_CONFIG || "{}");
  const answer_path = config.answer_path || "/workspace/answer.html";
  const html = fs.existsSync(answer_path) ? fs.readFileSync(answer_path, "utf8") : "";
  try {
    const [detail, reward] = await score(html, config);
    report(detail, reward);
  } catch (error) {
    report({ reason: "render_failed", error: String(error).slice(0, 400) }, 0.0);
  }
}

main();
