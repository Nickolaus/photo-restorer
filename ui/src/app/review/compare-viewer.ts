import {
  afterRenderEffect,
  Component,
  DestroyRef,
  effect,
  ElementRef,
  inject,
  input,
  model,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import OpenSeadragon from 'openseadragon';
import { Backend, Detail, Picture, Side } from '../set/backend';
import { Divider } from './divider';

export type CompareMode = 'slider' | 'side' | 'flip';

/**
 * Before and after as slider, side by side or flipped in place. All modes show the same spot at the
 * same size. Slider and flip use one viewer with both pictures on top of each other; side by side
 * adds a second one that follows the first.
 */
@Component({
  selector: 'phr-compare-viewer',
  imports: [Divider],
  host: { class: 'relative flex gap-1 overflow-hidden bg-black' },
  template: `
    <div class="relative h-full min-w-0 flex-1">
      <div #main class="h-full" role="img" [attr.aria-label]="label()"></div>
      @if (mode() === 'slider') {
        <phr-divider [(value)]="split" />
      }
      <span class="tag left-2">{{ mode() === 'flip' && side() === 'after' ? after : before }}</span>
      @if (mode() === 'slider') {
        <span class="tag right-2">{{ after }}</span>
      }
    </div>
    <div class="relative h-full min-w-0 flex-1" [hidden]="mode() !== 'side'">
      <div #second class="h-full" role="img" [attr.aria-label]="label()"></div>
      <span class="tag left-2">{{ after }}</span>
    </div>
    @if (failed()) {
      <p class="absolute inset-x-0 bottom-0 bg-surface-high p-3 text-error" role="alert" i18n>
        The picture cannot be read. Check that its files are still there.
      </p>
    }
  `,
  styles: `
    .tag {
      position: absolute;
      top: 8px;
      padding: 2px 8px;
      border-radius: 4px;
      pointer-events: none;
    }
  `,
})
export class CompareViewer {
  readonly picture = input.required<Picture>();
  readonly detail = input.required<Detail>();
  readonly mode = input.required<CompareMode>();
  /** the side that flip shows */
  readonly side = input<Side>('after');
  readonly split = model(50);
  /** size on the screen: 1 is one pixel of the picture per pixel of the screen */
  readonly zoom = signal(0);
  /** the picture whose result is drawn, at least in part */
  readonly visible = signal<Picture | undefined>(undefined);
  protected readonly failed = signal(false);
  protected readonly before = $localize`Before`;
  protected readonly after = $localize`After`;

  private readonly backend = inject(Backend);
  /** what the viewers were asked to show last */
  private opened: Picture | undefined;
  /** addresses of the tiles that are shown */
  private loaded: string | undefined;
  private readonly main = viewChild.required<ElementRef<HTMLElement>>('main');
  private readonly second = viewChild.required<ElementRef<HTMLElement>>('second');
  private viewers: { main: OpenSeadragon.Viewer; second: OpenSeadragon.Viewer } | undefined;
  private shownMode: CompareMode | undefined;
  /** the viewer that the user moves; the other one follows */
  private leader: OpenSeadragon.Viewer | undefined;
  /** Fit the picture again once the viewer has its new width, unless the user moves it before. */
  private refit = false;

  constructor() {
    afterRenderEffect(() => {
      const [picture, detail] = [this.picture(), this.detail()];
      untracked(() => this.load(picture, detail));
    });
    afterRenderEffect(() => {
      this.mode();
      this.detail();
      untracked(() => this.changeMode());
    });
    effect(() => {
      this.split();
      this.side();
      untracked(() => this.arrange());
    });
    inject(DestroyRef).onDestroy(() => {
      this.viewers?.main.destroy();
      this.viewers?.second.destroy();
    });
  }

  protected label(): string {
    return $localize`Before and after of ${this.picture().path}:path:`;
  }

  fit(): void {
    this.lead();
    this.viewers?.main.viewport.goHome(true);
  }

  /** One pixel of the picture on one pixel of the screen. */
  fullSize(): void {
    this.zoomTo(1);
  }

  zoomBy(factor: number): void {
    this.lead();
    const viewport = this.viewers?.main.viewport;
    viewport?.zoomBy(factor);
    viewport?.applyConstraints();
  }

  /** The arrow keys move the picture, by half of what is visible with Shift. */
  private key(viewer: OpenSeadragon.Viewer, e: KeyboardEvent): void {
    const direction = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    const to = direction[e.key as keyof typeof direction];
    if (!to || e.ctrlKey || e.altKey || e.metaKey) return;
    e.preventDefault();
    this.lead(viewer);
    const size = viewer.viewport.getBounds().getSize();
    const part = e.shiftKey ? 0.5 : 0.1;
    viewer.viewport.panBy(new OpenSeadragon.Point(to[0] * size.x * part, to[1] * size.y * part));
    viewer.viewport.applyConstraints();
  }

  private zoomTo(zoom: number): void {
    this.lead();
    const item = this.item(0);
    if (!item) return;
    const viewport = this.viewers!.main.viewport;
    viewport.zoomTo(item.imageToViewportZoom(zoom / devicePixelRatio), undefined, true);
    viewport.applyConstraints(true);
  }

  /** The buttons move the main viewer. */
  private lead(viewer = this.viewers?.main): void {
    this.leader = viewer;
    this.refit = false;
  }

  private item(index: number): OpenSeadragon.TiledImage | undefined {
    return this.viewers?.main.world.getItemAt(index);
  }

  /** The result, where the user sees it. */
  private result(): OpenSeadragon.TiledImage | undefined {
    return this.mode() === 'side' ? this.viewers?.second.world.getItemAt(0) : this.item(1);
  }

  private create(element: HTMLElement): OpenSeadragon.Viewer {
    const viewer = new OpenSeadragon.Viewer({
      element,
      // the same colors everywhere; the WebGL drawer was reported to change them slightly
      drawer: 'canvas',
      showNavigationControl: false,
      // its own keys would also turn and mirror the picture, see `key`
      keyboardNavEnabled: false,
      gestureSettingsMouse: { clickToZoom: false, dblClickToZoom: true },
      animationTime: 0.25,
      maxZoomPixelRatio: 8,
      visibilityRatio: 0.5,
      preserveImageSizeOnResize: true,
      silenceMultiImageWarnings: true,
      imageLoaderLimit: 8,
    });
    viewer.addHandler('tile-load-failed', () => this.failed.set(true));
    return viewer;
  }

  private load(picture: Picture, detail: Detail): void {
    const [before, after] = (['before', 'after'] as const).map((s) =>
      this.backend.tiles(picture, s),
    );
    // A run also reports pictures that stay as they are. Only what could not be read is tried again.
    const same = this.loaded === before + after;
    if (same && !this.failed()) return;
    this.loaded = before + after;
    this.opened = picture;
    this.visible.set(undefined);
    if (!this.viewers) {
      const main = this.create(this.main().nativeElement);
      const second = this.create(this.second().nativeElement);
      this.viewers = { main, second };
      this.leader = main;
      for (const viewer of [main, second]) {
        viewer.addHandler('viewport-change', () => this.moved(viewer));
        // a viewer that follows has also fitted the size it was given to its new width
        viewer.addHandler('after-resize', () =>
          requestAnimationFrame(() => this.leader && this.moved(this.leader)),
        );
        viewer.addHandler('canvas-press', () => this.lead(viewer));
        viewer.addHandler('canvas-scroll', () => this.lead(viewer));
        viewer.addHandler('canvas-key', (e) =>
          this.key(viewer, e.originalEvent as unknown as KeyboardEvent),
        );
      }
      main.addHandler('resize', () => this.arrange());
      main.addHandler('open', () => this.arrange());
      const drawn = (e: { tiledImage: OpenSeadragon.TiledImage }) => {
        if (e.tiledImage === this.result()) this.visible.set(this.opened);
      };
      main.addHandler('tile-drawn', drawn);
      second.addHandler('tile-drawn', drawn);
    }
    this.failed.set(false);
    const source = (url: string) => {
      return {
        tileSource: {
          width: detail.width,
          height: detail.height,
          tileSize: detail.tile_size,
          maxLevel: detail.max_level,
          getTileUrl: (level: number, x: number, y: number) => `${url}/${level}/${x}/${y}`,
        },
        x: 0,
        y: 0,
        width: 1,
        preload: true,
      };
    };
    const { main, second } = this.viewers;
    for (const viewer of [main, second]) Object.assign(viewer, { preserveViewport: same });
    main.open([source(before), source(after)] as never);
    second.open([source(after)] as never);
  }

  /**
   * Side by side halves the width. The viewers keep the spot and the size by themselves; only a
   * picture that filled its viewer should do so again.
   */
  private changeMode(): void {
    const from = this.shownMode;
    this.shownMode = this.mode();
    if (!from || from === this.shownMode || !this.viewers) return;
    const { main, second } = this.viewers;
    const home = main.viewport.getHomeBounds();
    const moved = main.viewport.getCenter().distanceTo(home.getCenter()) / home.width;
    const larger = main.viewport.getZoom() / main.viewport.getHomeZoom() - 1;
    this.refit = Math.abs(larger) < 0.001 && moved < 0.001;
    this.leader = main;
    const arrived = () => {
      // the viewer sets the old size again right after this event
      requestAnimationFrame(() => {
        if (this.refit) main.viewport.goHome(true);
        this.moved(main);
      });
    };
    main.addOnceHandler('after-resize', arrived);
    second.addOnceHandler('after-resize', arrived);
    main.forceResize();
    second.forceResize();
    this.arrange();
  }

  private moved(from: OpenSeadragon.Viewer): void {
    const item = this.item(0);
    if (!item || !this.viewers || from !== this.leader) return;
    const { main, second } = this.viewers;
    const to = from === main ? second : main;
    if (this.mode() === 'side' && to.world.getItemCount()) {
      to.viewport.zoomTo(from.viewport.getZoom(true), undefined, true);
      to.viewport.panTo(from.viewport.getCenter(true), true);
    }
    const zoom = item.viewportToImageZoom(main.viewport.getZoom(true));
    this.zoom.set(zoom * devicePixelRatio);
    this.arrange();
  }

  /** What the main viewer shows of the picture on top, which is after. */
  private arrange(): void {
    const [below, top] = [this.item(0), this.item(1)];
    if (!below || !top) return;
    const mode = this.mode();
    const showAfter = mode === 'slider' || (mode === 'flip' && this.side() === 'after');
    top.setOpacity(showAfter ? 1 : 0);
    if (mode !== 'slider') return top.setClip(null);
    const viewport = this.viewers!.main.viewport;
    const line = (viewport.getContainerSize().x * this.split()) / 100;
    const size = top.getContentSize();
    const x = top.viewerElementToImageCoordinates(new OpenSeadragon.Point(line, 0)).x;
    const left = Math.min(size.x, Math.max(0, x));
    // an empty clip would count as none
    top.setOpacity(left < size.x ? 1 : 0);
    top.setClip(new OpenSeadragon.Rect(left, 0, Math.max(1, size.x - left), size.y));
  }
}
