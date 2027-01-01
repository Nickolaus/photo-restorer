import {
  Component,
  computed,
  effect,
  inject,
  input,
  resource,
  signal,
  untracked,
  viewChild,
} from '@angular/core';
import { MatButton, MatIconButton } from '@angular/material/button';
import { MatButtonToggle, MatButtonToggleGroup } from '@angular/material/button-toggle';
import { MatIcon } from '@angular/material/icon';
import { Router, RouterLink } from '@angular/router';
import { Backend, Picture, Side } from '../set/backend';
import { SetStore } from '../set/set-store';
import { CompareMode, CompareViewer } from './compare-viewer';
import { NewResults } from './new-results';
import { VerdictPanel } from './verdict-panel';

/** One large picture, before and after. */
@Component({
  selector: 'phr-picture-page',
  imports: [
    CompareViewer,
    MatButton,
    MatButtonToggle,
    MatButtonToggleGroup,
    MatIcon,
    MatIconButton,
    NewResults,
    RouterLink,
    VerdictPanel,
  ],
  templateUrl: './picture-page.html',
  host: { class: 'flex h-full flex-col' },
})
export class PicturePage {
  readonly id = input.required<string>();
  protected readonly store = inject(SetStore);
  private readonly backend = inject(Backend);
  private readonly router = inject(Router);
  private readonly viewer = viewChild(CompareViewer);

  protected readonly mode = signal<CompareMode>('slider');
  protected readonly side = signal<Side>('after');
  protected readonly split = signal(50);
  protected readonly picture = computed(() => this.store.picture(this.id()));
  protected readonly index = computed(() => this.store.list().findIndex((p) => p.id === this.id()));
  protected readonly percent = computed(() => Math.round((this.viewer()?.zoom() ?? 0) * 100));
  /** A run also reports pictures that stay as they are: only another result is loaded. */
  private readonly result = computed(
    () => {
      const p = this.picture();
      return p?.version ? { id: p.id, version: p.version } : undefined;
    },
    { equal: (a, b) => a?.id === b?.id && a?.version === b?.version },
  );
  protected readonly detail = resource({
    params: () => this.result(),
    loader: async ({ params }) => ({ ...params, detail: await this.backend.detail(params.id) }),
  });
  protected readonly visible = computed(() => {
    const [p, seen] = [this.picture(), this.viewer()?.visible()];
    return !!seen && seen.id === p?.id && seen.version === p.version;
  });

  constructor() {
    effect(() => this.store.current.set(this.id()));
    // the files may be there again when the picture is reported again
    effect(() => {
      this.picture();
      untracked(() => this.detail.status() === 'error' && this.detail.reload());
    });
  }

  protected step(by: number): void {
    this.show(this.store.list()[this.index() + by]);
  }

  /** Go on with the next picture to review, from the start again after the last one. */
  protected nextToReview(): void {
    const list = this.store.list();
    const from = this.index() + 1;
    const order = [...list.slice(from), ...list.slice(0, from)];
    this.show(order.find((p) => p.state === 'to-review'));
  }

  private show(next: Picture | undefined): void {
    if (next) void this.router.navigate(['/review', next.id], { replaceUrl: true });
  }

  protected flip(): void {
    this.side.update((s) => (s === 'after' ? 'before' : 'after'));
  }

  protected fit(): void {
    this.viewer()?.fit();
  }

  protected fullSize(): void {
    this.viewer()?.fullSize();
  }

  protected zoomBy(factor: number): void {
    this.viewer()?.zoomBy(factor);
  }
}
