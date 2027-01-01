import { inject, provideEnvironmentInitializer } from '@angular/core';
import { MatIconRegistry } from '@angular/material/icon';
import { DomSanitizer } from '@angular/platform-browser';

/** Material Symbols (Apache-2.0), part of the program because it also works offline. */
const ICONS = {
  back: 'M400-80 0-480l400-400 71 71-329 329 329 329-71 71Z',
  next: 'm321-80-71-71 329-329-329-329 71-71 400 400L321-80Z',
  add: 'M440-440H200v-80h240v-240h80v240h240v80H520v240h-80v-240Z',
  remove: 'M200-440v-80h560v80H200Z',
  play: 'M320-200v-560l440 280-440 280Z',
  stop: 'M240-240v-480h480v480H240Z',
  warning: 'm40-120 440-760 440 760H40Zm400-120h80v-80h-80v80Zm0-120h80v-200h-80v200Z',
  handle:
    'M280-240 40-480l240-240 56 56-183 184 183 184-56 56Zm400 0-56-56 183-184-183-184 56-56 240 240-240 240Z',
};

export const provideIcons = () =>
  provideEnvironmentInitializer(() => {
    const registry = inject(MatIconRegistry);
    const sanitizer = inject(DomSanitizer);
    for (const [name, path] of Object.entries(ICONS)) {
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -960 960 960"><path d="${path}"/></svg>`;
      registry.addSvgIconLiteral(name, sanitizer.bypassSecurityTrustHtml(svg));
    }
  });
