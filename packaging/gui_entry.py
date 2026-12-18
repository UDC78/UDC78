import multiprocessing
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--classic" in sys.argv:                 # прежнее простое окно (tkinter)
        from aerocalc.gui import main
        main()
    else:
        from aerocalc.desktop import main
        raise SystemExit(main(sys.argv[1:]) or 0)
