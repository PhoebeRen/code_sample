'''
main entrance
'''
import sys
from loguru import logger
from dotenv import load_dotenv
from code_sample import samplecmd
from code_sample.samplecmd import root

logger.remove()
log_format = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level:<8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)
logger.add(sys.stderr, enqueue=True)
logger.add("code_sample.log", rotation = '1 week', format = log_format, enqueue = True, level = "DEBUG")

def entrance():
    try:
        load_dotenv()
        samplecmd.app(prog_name="main").main(sys.argv[1:])
    except SystemExit as error:
        if error.code !=0:
            logger.error("Command error, try --help")
    except:
        logger.exception('Unknown error')
        
            
    
