"""Start Foldwright:  python run.py"""
import multiprocessing

if __name__ == "__main__":
    multiprocessing.freeze_support()            # the simulation runs in a second process, also when packaged
    from foldwright.app import main
    main()
