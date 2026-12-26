//+------------------------------------------------------------------+
//| CFL_Trader — Expert Advisor: รับคำสั่งจาก Vibe agent ผ่านไฟล์ แล้วส่ง order ใน MT5
//|
//| *** ทำงานกับบัญชี DEMO เท่านั้น *** — บัญชีจริง/contest = ปฏิเสธทุกคำสั่งเปิดไม้ (เช็กทุกครั้ง)
//|
//| โปรโตคอล (MQL5\Files):
//|   Python เขียน  cfl_cmd_<id>.cmd   1 บรรทัด: id;action;symbol;side;lots;sl;tp;ticket;comment
//|                 action = OPEN | CLOSE | MODIFY
//|   EA ตอบ       cfl_res_<id>.csv   id;status;retcode;ticket;price;volume;message
//|   EA เขียนทุก InpSyncSec วินาที:
//|     cfl_account.csv    สถานะบัญชี + trade mode + offset เวลา server
//|     cfl_positions.csv  ไม้ที่เปิดอยู่ของ EA นี้ (magic เดียวกัน)
//|     cfl_specs.csv      spec ของแต่ละคู่ (tick value, lot step ...) ไว้คำนวณ lot ให้ตรงโบรก
//|     cfl_deals.csv      deal ปิดไม้ของ EA นี้ 14 วันล่าสุด (ไว้รู้ว่าโดน SL/TP ที่ราคาเท่าไหร่)
//|
//| ใช้: ลากไปวางบนกราฟใดก็ได้ 1 กราฟ + เปิดปุ่ม Algo Trading
//+------------------------------------------------------------------+
#property copyright "Computational Finance Lab"
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

input string InpSymbols   = "XAUUSD,EURUSD,GBPUSD,USDJPY,AUDUSD";
input long   InpMagic     = 880815;
input double InpMaxLots   = 1.0;     // เพดาน lot ต่อคำสั่ง (กันพิมพ์ผิด/บั๊ก)
input int    InpSyncSec   = 2;
input int    InpDeviation = 30;      // slippage ที่ยอมได้ (points)

// เปลี่ยนเป็น true ได้ด้วยการแก้ source เท่านั้น — ตั้งใจไม่ทำเป็น input
const bool ALLOW_REAL_ACCOUNT = false;

CTrade trade;
string g_base[];
string g_sym[];

string ResolveSymbol(const string base)
  {
   if(SymbolInfoInteger(base, SYMBOL_EXIST))
     {
      SymbolSelect(base, true);
      return base;
     }
   int total = SymbolsTotal(false);
   for(int i = 0; i < total; i++)
     {
      string s = SymbolName(i, false);
      if(StringFind(s, base) == 0)
        {
         SymbolSelect(s, true);
         return s;
        }
     }
   return "";
  }

string BrokerSymbol(const string base)
  {
   for(int i = 0; i < ArraySize(g_base); i++)
      if(g_base[i] == base)
         return g_sym[i];
   return "";
  }

string BaseSymbol(const string broker)
  {
   for(int i = 0; i < ArraySize(g_sym); i++)
      if(g_sym[i] == broker)
         return g_base[i];
   return broker;
  }

bool IsDemo()
  {
   return AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO;
  }

string TradeModeText()
  {
   long m = AccountInfoInteger(ACCOUNT_TRADE_MODE);
   if(m == ACCOUNT_TRADE_MODE_DEMO)
      return "DEMO";
   if(m == ACCOUNT_TRADE_MODE_CONTEST)
      return "CONTEST";
   return "REAL";
  }

long ServerOffsetSec()
  {
   return (long)(TimeTradeServer() - TimeGMT());
  }

void WriteAtomic(const string name, const string body)
  {
   string tmp = name + ".tmp";
   int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return;
   FileWriteString(h, body);
   FileClose(h);
   FileMove(tmp, 0, name, FILE_REWRITE);
  }

void Respond(const string id, const string status, uint retcode, ulong ticket, double price,
             double volume, const string msg)
  {
   WriteAtomic("cfl_res_" + id + ".csv",
               "id;status;retcode;ticket;price;volume;message\n" +
               StringFormat("%s;%s;%u;%I64u;%s;%s;%s\n", id, status, retcode, ticket,
                            DoubleToString(price, 8), DoubleToString(volume, 2), msg));
  }

double NormalizeLots(const string sym, double lots)
  {
   double step = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
   double vmin = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX);
   if(step <= 0)
      step = 0.01;
   lots = MathFloor(lots / step + 1e-9) * step;          // ปัดลงเสมอ — ไม่เสี่ยงเกินที่ขอ
   lots = MathMin(lots, MathMin(vmax, InpMaxLots));
   if(lots < vmin)
      return 0.0;
   return NormalizeDouble(lots, 2);
  }

bool FindPosition(ulong ticket)
  {
   if(!PositionSelectByTicket(ticket))
      return false;
   return PositionGetInteger(POSITION_MAGIC) == InpMagic;
  }

void HandleCommand(const string line)
  {
   string f[];
   if(StringSplit(line, ';', f) < 9)
     {
      Print("CFL_Trader: คำสั่งผิดรูปแบบ: ", line);
      return;
     }
   string id = f[0], action = f[1], base = f[2];
   int side = (int)StringToInteger(f[3]);
   double lots = StringToDouble(f[4]), sl = StringToDouble(f[5]), tp = StringToDouble(f[6]);
   ulong ticket = (ulong)StringToInteger(f[7]);
   string comment = f[8];

   if(action == "OPEN")
     {
      if(!IsDemo() && !ALLOW_REAL_ACCOUNT)
        {
         Respond(id, "REJECT_NOT_DEMO", 0, 0, 0, 0, "บัญชีนี้ไม่ใช่ demo (" + TradeModeText() + ")");
         return;
        }
      string sym = BrokerSymbol(base);
      if(sym == "")
        {
         Respond(id, "REJECT_SYMBOL", 0, 0, 0, 0, "โบรกไม่มี " + base);
         return;
        }
      double v = NormalizeLots(sym, lots);
      if(v <= 0)
        {
         Respond(id, "REJECT_LOTS", 0, 0, 0, 0, "lot ต่ำกว่าขั้นต่ำของโบรกหรือเกิน InpMaxLots");
         return;
        }
      int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      sl = NormalizeDouble(sl, digits);
      tp = tp > 0 ? NormalizeDouble(tp, digits) : 0.0;
      bool ok = side > 0 ? trade.Buy(v, sym, 0.0, sl, tp, comment)
                         : trade.Sell(v, sym, 0.0, sl, tp, comment);
      uint rc = trade.ResultRetcode();
      if(ok && (rc == TRADE_RETCODE_DONE || rc == TRADE_RETCODE_PLACED))
        {
         ulong deal = trade.ResultDeal();
         ulong pos = 0;
         if(deal > 0 && HistoryDealSelect(deal))
            pos = (ulong)HistoryDealGetInteger(deal, DEAL_POSITION_ID);
         Respond(id, "FILLED", rc, pos, trade.ResultPrice(), trade.ResultVolume(), "");
        }
      else
         Respond(id, "ERROR", rc, 0, 0, 0, trade.ResultRetcodeDescription());
      return;
     }

   if(action == "CLOSE")
     {
      if(!FindPosition(ticket))
        {
         Respond(id, "NOT_FOUND", 0, ticket, 0, 0, "ไม่พบไม้ของ EA นี้");
         return;
        }
      bool ok = trade.PositionClose(ticket, InpDeviation);
      uint rc = trade.ResultRetcode();
      Respond(id, ok && rc == TRADE_RETCODE_DONE ? "CLOSED" : "ERROR", rc, ticket,
              trade.ResultPrice(), trade.ResultVolume(), ok ? "" : trade.ResultRetcodeDescription());
      return;
     }

   if(action == "MODIFY")
     {
      if(!FindPosition(ticket))
        {
         Respond(id, "NOT_FOUND", 0, ticket, 0, 0, "ไม่พบไม้ของ EA นี้");
         return;
        }
      bool ok = trade.PositionModify(ticket, sl, tp);
      uint rc = trade.ResultRetcode();
      Respond(id, ok && rc == TRADE_RETCODE_DONE ? "MODIFIED" : "ERROR", rc, ticket, 0, 0,
              ok ? "" : trade.ResultRetcodeDescription());
      return;
     }
   Respond(id, "REJECT_ACTION", 0, 0, 0, 0, "action ไม่รู้จัก: " + action);
  }

void PollCommands()
  {
   string name;
   long h = FileFindFirst("cfl_cmd_*.cmd", name);
   if(h == INVALID_HANDLE)
      return;
   string names[];
   do
     {
      int n = ArraySize(names);
      ArrayResize(names, n + 1);
      names[n] = name;
     }
   while(FileFindNext(h, name));
   FileFindClose(h);
   for(int i = 0; i < ArraySize(names); i++)
     {
      int fh = FileOpen(names[i], FILE_READ | FILE_TXT | FILE_ANSI);
      if(fh == INVALID_HANDLE)
         continue;
      string line = FileReadString(fh);
      FileClose(fh);
      FileDelete(names[i]);          // ลบก่อนทำ — คำสั่งเดียวกันจะไม่ถูกส่งซ้ำแม้ EA restart
      HandleCommand(line);
     }
  }

void SyncState()
  {
   long off = ServerOffsetSec();
   string acc = "login;server;trade_mode;currency;balance;equity;margin_free;leverage;gmt_unix;server_offset_sec;algo_allowed\n";
   acc += StringFormat("%I64d;%s;%s;%s;%.2f;%.2f;%.2f;%I64d;%I64d;%I64d;%d\n",
                       AccountInfoInteger(ACCOUNT_LOGIN), AccountInfoString(ACCOUNT_SERVER), TradeModeText(),
                       AccountInfoString(ACCOUNT_CURRENCY), AccountInfoDouble(ACCOUNT_BALANCE),
                       AccountInfoDouble(ACCOUNT_EQUITY), AccountInfoDouble(ACCOUNT_MARGIN_FREE),
                       AccountInfoInteger(ACCOUNT_LEVERAGE), (long)TimeGMT(), off,
                       (int)(TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) && MQLInfoInteger(MQL_TRADE_ALLOWED)));
   WriteAtomic("cfl_account.csv", acc);

   string pos = "ticket;symbol;broker_symbol;side;volume;price_open;sl;tp;profit;swap;open_gmt_unix;comment\n";
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong t = PositionGetTicket(i);
      if(t == 0 || PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;
      string bs = PositionGetString(POSITION_SYMBOL);
      int side = PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY ? 1 : -1;
      pos += StringFormat("%I64u;%s;%s;%d;%.2f;%s;%s;%s;%.2f;%.2f;%I64d;%s\n", t, BaseSymbol(bs), bs, side,
                          PositionGetDouble(POSITION_VOLUME),
                          DoubleToString(PositionGetDouble(POSITION_PRICE_OPEN), 8),
                          DoubleToString(PositionGetDouble(POSITION_SL), 8),
                          DoubleToString(PositionGetDouble(POSITION_TP), 8),
                          PositionGetDouble(POSITION_PROFIT), PositionGetDouble(POSITION_SWAP),
                          (long)PositionGetInteger(POSITION_TIME) - off, PositionGetString(POSITION_COMMENT));
     }
   WriteAtomic("cfl_positions.csv", pos);

   string sp = "symbol;broker_symbol;digits;point;tick_size;tick_value;contract_size;vol_min;vol_step;vol_max;stops_level;bid;ask\n";
   for(int i = 0; i < ArraySize(g_base); i++)
     {
      string s = g_sym[i];
      if(s == "")
         continue;
      sp += StringFormat("%s;%s;%d;%s;%s;%s;%s;%.2f;%.2f;%.2f;%d;%s;%s\n", g_base[i], s,
                         (int)SymbolInfoInteger(s, SYMBOL_DIGITS),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_POINT), 10),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_TRADE_TICK_SIZE), 10),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_TRADE_TICK_VALUE), 10),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_TRADE_CONTRACT_SIZE), 4),
                         SymbolInfoDouble(s, SYMBOL_VOLUME_MIN), SymbolInfoDouble(s, SYMBOL_VOLUME_STEP),
                         SymbolInfoDouble(s, SYMBOL_VOLUME_MAX),
                         (int)SymbolInfoInteger(s, SYMBOL_TRADE_STOPS_LEVEL),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_BID), 8),
                         DoubleToString(SymbolInfoDouble(s, SYMBOL_ASK), 8));
     }
   WriteAtomic("cfl_specs.csv", sp);

   string dl = "position_id;symbol;price;volume;profit;time_gmt_unix;reason\n";
   if(HistorySelect(TimeCurrent() - 14 * 86400, TimeCurrent() + 86400))
     {
      for(int i = HistoryDealsTotal() - 1; i >= 0; i--)
        {
         ulong d = HistoryDealGetTicket(i);
         if(d == 0 || HistoryDealGetInteger(d, DEAL_MAGIC) != InpMagic)
            continue;
         if(HistoryDealGetInteger(d, DEAL_ENTRY) != DEAL_ENTRY_OUT)
            continue;
         long r = HistoryDealGetInteger(d, DEAL_REASON);
         string why = r == DEAL_REASON_SL ? "sl" : r == DEAL_REASON_TP ? "tp" : r == DEAL_REASON_SO ? "stopout" : "close";
         double pnl = HistoryDealGetDouble(d, DEAL_PROFIT) + HistoryDealGetDouble(d, DEAL_SWAP)
                      + HistoryDealGetDouble(d, DEAL_COMMISSION);
         dl += StringFormat("%I64d;%s;%s;%.2f;%.2f;%I64d;%s\n", HistoryDealGetInteger(d, DEAL_POSITION_ID),
                            BaseSymbol(HistoryDealGetString(d, DEAL_SYMBOL)),
                            DoubleToString(HistoryDealGetDouble(d, DEAL_PRICE), 8),
                            HistoryDealGetDouble(d, DEAL_VOLUME), pnl,
                            (long)HistoryDealGetInteger(d, DEAL_TIME) - off, why);
        }
     }
   WriteAtomic("cfl_deals.csv", dl);
  }

int OnInit()
  {
   StringSplit(InpSymbols, ',', g_base);
   ArrayResize(g_sym, ArraySize(g_base));
   for(int i = 0; i < ArraySize(g_base); i++)
     {
      StringTrimLeft(g_base[i]);
      StringTrimRight(g_base[i]);
      g_sym[i] = ResolveSymbol(g_base[i]);
      PrintFormat("CFL_Trader: %s -> %s", g_base[i], g_sym[i] == "" ? "(ไม่พบในโบรกนี้)" : g_sym[i]);
     }
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(InpDeviation);
   trade.SetTypeFillingBySymbol(g_sym[0] != "" ? g_sym[0] : _Symbol);
   if(!IsDemo() && !ALLOW_REAL_ACCOUNT)
      Alert("CFL_Trader: บัญชีนี้เป็น ", TradeModeText(), " — EA จะปฏิเสธทุกคำสั่งเปิดไม้ (demo เท่านั้น)");
   PrintFormat("CFL_Trader: %s %s, server GMT offset %+.1f h", AccountInfoString(ACCOUNT_SERVER),
               TradeModeText(), (double)ServerOffsetSec() / 3600.0);
   EventSetTimer(1);
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
  }

void OnTimer()
  {
   static datetime last_sync = 0;
   PollCommands();
   if(TimeLocal() - last_sync >= InpSyncSec)
     {
      SyncState();
      last_sync = TimeLocal();
     }
  }
//+------------------------------------------------------------------+
