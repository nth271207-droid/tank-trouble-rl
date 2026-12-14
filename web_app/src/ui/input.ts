export class KeyboardController {
  private readonly keysDown = new Set<string>();
  private readonly onTogglePause: () => void;
  private readonly onNewMaze: () => void;
  private readonly onToggleXRay: () => void;
  private readonly onToggleSound?: () => void;

  constructor(callbacks: {
    onTogglePause: () => void;
    onNewMaze: () => void;
    onToggleXRay: () => void;
    onToggleSound?: () => void;
  }) {
    this.onTogglePause = callbacks.onTogglePause;
    this.onNewMaze = callbacks.onNewMaze;
    this.onToggleXRay = callbacks.onToggleXRay;
    this.onToggleSound = callbacks.onToggleSound;
    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
  }

  private readonly handleKeyDown = (e: KeyboardEvent): void => {
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    const code = e.code;
    if (
      code === 'Space' ||
      code === 'ArrowUp' ||
      code === 'ArrowDown' ||
      code === 'ArrowLeft' ||
      code === 'ArrowRight'
    ) {
      e.preventDefault();
    }

    if (!e.repeat) {
      if (code === 'KeyP') this.onTogglePause();
      else if (code === 'KeyR') this.onNewMaze();
      else if (code === 'KeyX') this.onToggleXRay();
      else if (code === 'KeyM') this.onToggleSound?.();
    }

    this.keysDown.add(code);
  };

  private readonly handleKeyUp = (e: KeyboardEvent): void => {
    this.keysDown.delete(e.code);
  };

  private readonly handleBlur = (): void => {
    this.keysDown.clear();
  };

  getHumanAction(): [number, number, number] {
    const forward = this.keysDown.has('KeyW') || this.keysDown.has('ArrowUp');
    const backward = this.keysDown.has('KeyS') || this.keysDown.has('ArrowDown');
    const left = this.keysDown.has('KeyA') || this.keysDown.has('ArrowLeft');
    const right = this.keysDown.has('KeyD') || this.keysDown.has('ArrowRight');
    const fire = this.keysDown.has('Space') ? 1 : 0;

    let move = 1;
    if (forward && !backward) move = 2;
    else if (backward && !forward) move = 0;

    let turn = 1;
    if (left && !right) turn = 0;
    else if (right && !left) turn = 2;

    return [move, turn, fire];
  }

  destroy(): void {
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
  }
}
