import { TestBed } from '@angular/core/testing';
import { Backend, Changes, Picture } from './backend';
import { SetStore } from './set-store';

const picture = (id: string, state: Picture['state'], revision = 1): Picture => ({
  id,
  path: `${id}.jpg`,
  state,
  warnings: [],
  error: null,
  version: state === 'waiting' || state === 'failed' ? null : `v${revision}`,
  decided: false,
  note: null,
  changed_since_approval: false,
  adjusted: false,
  revision,
});

const changes = (revision: number, pictures: Picture[], active = false): Changes => ({
  revision,
  pictures,
  run: {
    active,
    starting: false,
    stopping: false,
    started: null,
    images: 0,
    settled: 0,
    failed: 0,
    working_on: {},
    ended: false,
    interrupted: false,
    stopped: null,
  },
  broken_off: false,
  problem: null,
});

describe('SetStore', () => {
  const backend = {
    chooseSet: vi.fn(),
    reopenSet: vi.fn(),
    changes: vi.fn(),
    startRun: vi.fn(),
    judge: vi.fn(),
  };
  let store: SetStore;

  beforeEach(() => {
    vi.useFakeTimers();
    vi.resetAllMocks();
    TestBed.configureTestingModule({ providers: [{ provide: Backend, useValue: backend }] });
    store = TestBed.inject(SetStore);
  });

  afterEach(() => vi.useRealTimers());

  const open = async () => {
    backend.chooseSet.mockResolvedValue({ name: 'Slides', config: 'config.toml' });
    backend.changes.mockResolvedValueOnce(
      changes(
        1,
        [picture('a', 'waiting'), picture('b', 'to-review'), picture('c', 'waiting')],
        true,
      ),
    );
    await store.choose();
  };

  it('holds new results back until the user asks, and keeps the order of the set', async () => {
    await open();
    expect(store.list().map((p) => p.id)).toEqual(['b']);
    expect(store.waiting()).toBe(2);

    backend.changes.mockResolvedValue(changes(2, [picture('a', 'to-review', 2)], true));
    await vi.advanceTimersByTimeAsync(1000);
    expect(backend.changes).toHaveBeenLastCalledWith(1);
    expect(store.list().map((p) => p.id)).toEqual(['b']);
    expect(store.fresh()).toBe(1);

    store.showFresh();
    expect(store.list().map((p) => p.id)).toEqual(['a', 'b']);
    expect(store.fresh()).toBe(0);
  });

  it('keeps a picture in its place while a run makes it again', async () => {
    await open();
    backend.changes.mockResolvedValueOnce(changes(2, [picture('b', 'waiting', 2)]));
    await vi.advanceTimersByTimeAsync(1000);
    expect(store.list().map((p) => [p.id, p.state])).toEqual([['b', 'waiting']]);
    expect(store.waiting()).toBe(3);
    expect(store.fresh()).toBe(0);
  });

  it('does not use an answer about the set before', async () => {
    await open();
    let answer!: (late: Changes) => void;
    backend.changes.mockReturnValueOnce(new Promise<Changes>((done) => (answer = done)));
    await vi.advanceTimersByTimeAsync(1000);
    backend.changes.mockResolvedValueOnce(changes(1, [picture('z', 'to-review')]));
    const opening = store.choose();
    await vi.advanceTimersByTimeAsync(0);
    answer(changes(9, [picture('b', 'failed', 9)]));
    await opening;
    expect(backend.changes).toHaveBeenLastCalledWith(0);
    expect(store.list().map((p) => p.id)).toEqual(['z']);
    expect(store.total()).toBe(1);
  });

  it('asks for the next set after the one before is open', async () => {
    let fail!: (reason: string) => void;
    backend.reopenSet.mockReturnValue(new Promise((_, reject) => (fail = reject)));
    backend.chooseSet.mockResolvedValue({ name: 'Chosen', config: 'b.toml' });
    backend.changes.mockResolvedValue(changes(1, [picture('b', 'to-review')]));
    const reopened = store.reopenSet();
    const chosen = store.choose();
    await vi.advanceTimersByTimeAsync(0);
    expect(store.busy()).toBe(true);
    expect(backend.chooseSet).not.toHaveBeenCalled();

    fail('the drive is gone');
    expect(await Promise.all([reopened, chosen])).toEqual([false, true]);
    expect(store.busy()).toBe(false);
    expect(store.opened()?.name).toBe('Chosen');
    expect(store.error()).toBeNull();
  });

  it('goes on asking after an error', async () => {
    await open();
    backend.changes.mockRejectedValueOnce('gone');
    backend.changes.mockResolvedValue(changes(3, [picture('c', 'failed', 3)]));
    await vi.advanceTimersByTimeAsync(2000);
    expect(store.fresh()).toBe(1);
  });

  it('shows why a command failed', async () => {
    await open();
    backend.startRun.mockRejectedValue('a run is already at work');
    await store.startRun();
    expect(store.error()).toBe('a run is already at work');
  });

  it('does not show an error about the set before', async () => {
    await open();
    let fail!: (reason: string) => void;
    backend.startRun.mockReturnValue(new Promise((_, reject) => (fail = reject)));
    const started = store.startRun();
    backend.changes.mockResolvedValue(changes(1, [picture('z', 'to-review')]));
    await store.choose();
    fail('the config names other folders now');
    await started;
    expect(store.error()).toBeNull();
  });

  it('keeps the comment until it is saved', async () => {
    await open();
    const b = store.picture('b')!;
    store.setDraft('b', 'too dark');
    backend.judge.mockRejectedValueOnce('this picture has a new result: look at it first');
    expect(await store.judge(b, 'rework', 'too dark')).toBe(false);
    expect(store.draft('b')).toBe('too dark');

    backend.changes.mockResolvedValue(changes(2, [picture('b', 'rework', 2)]));
    expect(await store.judge(b, 'rework', 'too dark')).toBe(true);
    expect(backend.judge).toHaveBeenLastCalledWith('b', 'rework', 'v1', 'too dark');
    expect(store.draft('b')).toBe('');
  });

  it('keeps what was written while the comment was saved', async () => {
    await open();
    store.setDraft('b', 'too dark');
    backend.changes.mockResolvedValue(changes(2, [picture('b', 'rework', 2)]));
    let save!: () => void;
    backend.judge.mockReturnValueOnce(new Promise<void>((done) => (save = done)));
    const saved = store.judge(store.picture('b')!, 'rework', 'too dark');
    store.setDraft('b', 'too dark, and too blue');
    save();
    expect(await saved).toBe(true);
    expect(store.draft('b')).toBe('too dark, and too blue');
  });

  it('keeps the open set when the user cancels the choice or it fails', async () => {
    await open();
    backend.chooseSet.mockResolvedValue(null);
    expect(await store.choose()).toBe(false);
    backend.chooseSet.mockRejectedValue('no input_dir');
    expect(await store.choose()).toBe(false);
    expect(store.opened()?.name).toBe('Slides');
    expect(store.total()).toBe(3);
  });
});
