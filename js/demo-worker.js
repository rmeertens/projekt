// Renders one synthetic demo image off the main thread (see renderAll in demo.js).
import { renderPixels } from './demo.js';

self.onmessage = (e) => {
  const { id, cam, car } = e.data;
  const px = renderPixels(cam, car);
  self.postMessage({ id, px }, [px.buffer]);
};
