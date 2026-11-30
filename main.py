import tkinter as tk
from src.gui import SimilarImagesApp, enable_hidpi


if __name__ == "__main__":
    enable_hidpi()
    root = tk.Tk()
    app = SimilarImagesApp(root)
    root.mainloop()
